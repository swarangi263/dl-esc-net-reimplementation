"""
Full ESC-Net model.

Paper:
    Section 3.1 - Overall Architecture, Figure 2

    image I, class names T
        |
        CLIP encoders -> F_v [B,C,H,W], F_l [Nc,C]
        Eq. (1)       -> C_v&l [B,Nc,H,W]
        |
        N x ESC-Block (N = 4):
            PPG(C_v&l)               -> pseudo points + masks   (3.3)
            SAM prompt encoder       -> P_sparse, P_dense       (3.3)
            SAM block(F_v, P)        -> F'_v                    (3.4)
            VLF(C_v&l, F'_v, F_l)    -> C'_v&l [B,Nc,W,H,W]     (3.5)
        |
        mask decoder(C'_v&l, CLIP skips) -> M [B,Nc,4H,4W]      (3.6)

Between ESC blocks:

    F_v   <- F'_v      the refined image feature is passed on
    C_v&l <- C_v&l + head(C'_v&l)

The paper says C_v&l is "progressively refined" by the N blocks but
does not say how the W-channel C'_v&l becomes the 1-channel map that
the next PPG and VLF read. We use a 1x1 conv head (W -> 1) added as a
residual to the previous map and ZERO-initialized, so at the start of
training every PPG sees the original cosine correlation (where the
PPG temperature 0.01 is calibrated) and the head learns corrections
through the next VLF. The last block has no head; its C'_v&l goes to
the decoder.

Optimizer (paper Section 4.3): AdamW, lr 2e-6 for the CLIP encoder
and SAM parts, 2e-4 for everything else. See ``parameter_groups``.
"""

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.clip_encoder import DEFAULT_PROMPT_TEMPLATE, ESCNetCLIPEncoder
from models.correlation import VisionLanguageCorrelation
from models.ppg import PseudoPromptGenerator
from models.sam_prompt import (
    SAMPromptEncoderBridge,
    load_sam_checkpoint,
)
from models.sam_block import (
    SAMBlock,
    SAM_NUM_PRETRAINED_LAYERS,
)
from models.vlf import (
    VisionLanguageFusion,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_HEAD_DIM,
    DEFAULT_MLP_RATIO,
)
from models.mask_decoder import (
    MaskDecoder,
    DEFAULT_DECODER_DIMS,
    DEFAULT_SKIP_DIMS,
    default_skip_layers,
)


class ESCNet(nn.Module):
    """
    ESC-Net: Effective SAM Combination for open-vocabulary semantic
    segmentation.

    Parameters (paper values as defaults where the paper gives one)
    ----------
    clip_model : str
        "ViT-B/16" or "ViT-L/14".

    image_size : int
        336 (paper Sec. 4.3).

    fine_tune_attention : bool
        True: fine-tune CLIP attention layers (paper Sec. 4.3).

    sam_checkpoint : str, optional
        Official SAM checkpoint. Loaded once and used for the prompt
        encoder and every SAM block.

    sam_pretrained : bool
        False gives the "rand init" SAM ablation (Table 2 (b)).

    class_chunk_size, checkpoint_chunks
        Memory options of the SAM blocks, VLF blocks and decoder
        (see models/chunking.py). They do not change the output.

    num_blocks : int
        N, number of ESC blocks. 4 (paper Sec. 4.3).

    num_objects : int
        N_o, PPG points / masks per class. 5 (paper Sec. 4.3).

    Remaining arguments are implementation choices; see the READMEs.
    """

    def __init__(
        self,
        clip_model: str = "ViT-B/16",
        image_size: int = 336,
        device: str = "cuda",
        fine_tune_attention: bool = True,
        clip_fine_tune_policy: str = "all_attn",
        clip_dense_last_layer: bool = False,
        clip_prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
        clip_normalize_vision_input: bool = True,
        sam_checkpoint: Optional[str] = None,
        sam_pretrained: bool = True,
        sam_per_class_vlf: bool = False,
        class_chunk_size: Optional[int] = 16,
        checkpoint_chunks: bool = False,
        num_blocks: int = 4,
        # PPG
        num_objects: int = 5,
        ppg_alpha: float = 0.5,
        ppg_temperature: float = 0.01,
        ppg_softmax_dim: str = "class",
        ppg_kmeans_iters: int = 10,
        mask_logit_eps: float = 1e-4,
        # VLF
        vlf_dim: Optional[int] = None,
        vlf_window_size: int = DEFAULT_WINDOW_SIZE,
        vlf_head_dim: int = DEFAULT_HEAD_DIM,
        vlf_mlp_ratio: float = DEFAULT_MLP_RATIO,
        vlf_shift_every_other_block: bool = True,
        vlf_corr_kernel: int = 1,
        vlf_guidance_dim: Optional[int] = None,
        # Decoder
        decoder_dims: Sequence[int] = DEFAULT_DECODER_DIMS,
        skip_dims: Sequence[int] = DEFAULT_SKIP_DIMS,
        decoder_skip_upsample: str = "bilinear",
        skip_layers: Optional[Sequence[int]] = None,
    ):
        super().__init__()

        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1.")

        if sam_pretrained and sam_checkpoint is None:
            raise ValueError(
                "sam_pretrained=True needs a sam_checkpoint."
            )

        self.image_size = image_size
        self.num_blocks = num_blocks

        # -------------------------------------------------------------
        # CLIP (Sec. 3.1, 3.2)
        # -------------------------------------------------------------

        self.clip_encoder = ESCNetCLIPEncoder(
            model_name=clip_model,
            device=device,
            fine_tune_attention=fine_tune_attention,
            fine_tune_policy=clip_fine_tune_policy,
            dense_last_layer=clip_dense_last_layer,
            prompt_template=clip_prompt_template,
        )

        # OpenAI CLIP loads fp16 weights on CUDA. Keep everything in
        # fp32 so the CLIP attention layers can be fine-tuned.
        self.clip_encoder.model.float()

        if not fine_tune_attention:
            self.clip_encoder.freeze_all()

        self.correlation = VisionLanguageCorrelation(normalize=True)

        dim = self.clip_encoder.embed_dim
        vision_width = self.clip_encoder.vision_width
        patch_size = self.clip_encoder.model.visual.conv1.kernel_size[0]

        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size {image_size} is not a multiple of the "
                f"CLIP patch size {patch_size}."
            )

        # VLF width W; C'_v&l, the correlation heads and the decoder
        # input use it. None = CLIP width.
        vlf_dim = dim if vlf_dim is None else vlf_dim

        self.dim = dim
        self.vlf_dim = vlf_dim

        # [ablation] True: the L2-normalised F_v goes to the first SAM
        # block and the VLF (all runs up to N). False: the raw F_v
        # (after ln_post + projection, CAT-Seg's appearance guidance);
        # the correlation (Eq. 1) normalises it either way.
        self.normalize_vision_input = clip_normalize_vision_input

        # [diagnostic, eval only] None, "no_prompts" (PPG prompts
        # zeroed before the SAM blocks) or "no_sam" (SAM blocks
        # skipped, F'_v = F_v). Set by evaluate.py --bypass.
        self.sam_bypass: Optional[str] = None

        # [ablation] VLF of class n reads Conv(F^n_v) instead of the
        # shared class mean F'_v. F'_v passed to the next block is
        # unchanged.
        self.sam_per_class_vlf = sam_per_class_vlf
        self.grid_size = image_size // patch_size

        # -------------------------------------------------------------
        # SAM checkpoint, read once
        # -------------------------------------------------------------

        sam_state = (
            load_sam_checkpoint(sam_checkpoint)
            if sam_pretrained
            else None
        )

        # -------------------------------------------------------------
        # PPG + SAM prompt encoder (Sec. 3.3), shared by all blocks
        # -------------------------------------------------------------

        self.ppg = PseudoPromptGenerator(
            num_objects=num_objects,
            alpha=ppg_alpha,
            temperature=ppg_temperature,
            softmax_dim=ppg_softmax_dim,
            kmeans_iters=ppg_kmeans_iters,
            image_size=image_size,
        )

        self.prompt_encoder = SAMPromptEncoderBridge(
            feature_size=self.grid_size,
            image_size=image_size,
            checkpoint=sam_state,
            mask_logit_eps=mask_logit_eps,
        )

        # -------------------------------------------------------------
        # N ESC blocks: SAM block (3.4) + VLF (3.5)
        # -------------------------------------------------------------

        self.sam_blocks = nn.ModuleList([
            SAMBlock(
                vision_dim=dim,
                sam_layer_index=i % SAM_NUM_PRETRAINED_LAYERS,
                checkpoint=sam_state,
                class_chunk_size=class_chunk_size,
                checkpoint_chunks=checkpoint_chunks,
            )
            for i in range(num_blocks)
        ])

        self.vlf_blocks = nn.ModuleList([
            VisionLanguageFusion(
                dim=vlf_dim,
                vision_dim=dim,
                text_dim=dim,
                num_heads=vlf_dim // vlf_head_dim,
                window_size=vlf_window_size,
                shift=vlf_shift_every_other_block and (i % 2 == 1),
                mlp_ratio=vlf_mlp_ratio,
                corr_kernel=vlf_corr_kernel,
                guidance_dim=vlf_guidance_dim,
                class_chunk_size=class_chunk_size,
                checkpoint_chunks=checkpoint_chunks,
            )
            for i in range(num_blocks)
        ])

        self.correlation_heads = nn.ModuleList()

        for _ in range(num_blocks - 1):

            head = nn.Conv2d(vlf_dim, 1, kernel_size=1)

            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

            self.correlation_heads.append(head)

        del sam_state

        # -------------------------------------------------------------
        # Mask decoder (3.6)
        # -------------------------------------------------------------

        self.skip_layers = tuple(
            default_skip_layers(self.clip_encoder.num_vision_layers)
            if skip_layers is None
            else skip_layers
        )

        self.decoder = MaskDecoder(
            in_dim=vlf_dim,
            skip_in_dims=[vision_width] * len(self.skip_layers),
            decoder_dims=decoder_dims,
            skip_dims=skip_dims,
            skip_upsample=decoder_skip_upsample,
            class_chunk_size=class_chunk_size,
            checkpoint_chunks=checkpoint_chunks,
        )

        self.to(self.clip_encoder.device)

    # -----------------------------------------------------------------
    # Construction from configs/escnet.yaml
    # -----------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config: Dict,
        device: str = "cuda",
        **overrides,
    ) -> "ESCNet":
        """
        Build ESC-Net from the parsed configs/escnet.yaml dict.
        Keyword overrides take precedence (e.g. clip_model="ViT-B/16").
        """

        ppg = config.get("ppg", {})
        sam = config.get("sam", {})
        sam_block = config.get("sam_block", {})
        vlf = config.get("vlf", {})
        decoder = config.get("decoder", {})

        kwargs = dict(
            clip_model=config["clip"]["backbone"],
            image_size=config["data"]["image_size"],
            fine_tune_attention=config["clip"].get(
                "fine_tune_attention", True,
            ),
            clip_fine_tune_policy=config["clip"].get("fine_tune_policy","all_attn",),
            clip_dense_last_layer=config["clip"].get("dense_last_layer", False),
            clip_prompt_template=config["clip"].get(
                "prompt_template", DEFAULT_PROMPT_TEMPLATE,
            ),
            clip_normalize_vision_input=config["clip"].get(
                "normalize_vision_input", True,
            ),
            sam_checkpoint=sam.get("checkpoint"),
            sam_pretrained=sam_block.get("pretrained", True),
            sam_per_class_vlf=sam_block.get("per_class_vlf", False),
            num_blocks=config["esc"]["num_blocks"],
            class_chunk_size=config["esc"].get("class_chunk_size", 16),
            checkpoint_chunks=config["esc"].get("checkpoint_chunks", False),
            num_objects=ppg.get("num_objects", 5),
            ppg_alpha=ppg.get("alpha", 0.5),
            ppg_temperature=ppg.get("temperature", 0.01),
            ppg_softmax_dim=ppg.get("softmax_dim", "class"),
            ppg_kmeans_iters=ppg.get("kmeans_iters", 10),
            mask_logit_eps=sam.get("mask_logit_eps", 1e-4),
            vlf_dim=vlf.get("dim"),
            vlf_window_size=vlf.get("window_size", DEFAULT_WINDOW_SIZE),
            vlf_head_dim=vlf.get("head_dim", DEFAULT_HEAD_DIM),
            vlf_mlp_ratio=vlf.get("mlp_ratio", DEFAULT_MLP_RATIO),
            vlf_shift_every_other_block=vlf.get(
                "shift_every_other_block", True,
            ),
            vlf_corr_kernel=vlf.get("corr_kernel", 1),
            vlf_guidance_dim=vlf.get("guidance_dim"),
            decoder_dims=tuple(
                decoder.get("decoder_dims", DEFAULT_DECODER_DIMS)
            ),
            skip_dims=tuple(decoder.get("skip_dims", DEFAULT_SKIP_DIMS)),
            decoder_skip_upsample=decoder.get("skip_upsample", "bilinear"),
            skip_layers=decoder.get("skip_layers"),
        )

        kwargs.update(overrides)

        return cls(device=device, **kwargs)

    # -----------------------------------------------------------------
    # Stages (exposed separately so each can be tested on its own)
    # -----------------------------------------------------------------

    def encode(
        self,
        images: torch.Tensor,
        class_names: Sequence[str],
    ) -> Dict[str, object]:
        """
        CLIP + Eq. (1).

        Returns
        -------
        dict
            vision_features  F_v   [B, C, H, W]
            text_features    F_l   [Nc, C]
            correlation      C_v&l [B, Nc, H, W]
            skips            list of [B, width, H, W], coarse first
        """

        # The correlation normalises F_v itself, so this only changes
        # what the ESC blocks receive.
        F_v, skips = self.clip_encoder.encode_image_multilevel(
            images,
            intermediate_layers=self.skip_layers,
            normalize=self.normalize_vision_input,
        )

        F_l = self.clip_encoder.encode_text(
            class_names,
            normalize=True,
        )

        C_vl = self.correlation(F_v, F_l)

        return {
            "vision_features": F_v,
            "text_features": F_l,
            "correlation": C_vl,
            "skips": skips,
        }

    def esc_block(
        self,
        index: int,
        vision_features: torch.Tensor,
        correlation: torch.Tensor,
        text_features: torch.Tensor,
        stop_after_sam: bool = False,
    ) -> Dict[str, object]:
        """
        One ESC block: PPG -> prompt encoder -> SAM block -> VLF.

        Returns
        -------
        dict
            ppg                     PPG outputs (points, masks, ...)
            prompts                 P_sparse, P_dense, dense_pe
            vision_features         F'_v      [B, C, H, W]
            correlation_embedding   C'_v&l    [B, Nc, W, H, W]
            next_correlation        C_v&l for the next block
                                    [B, Nc, H, W], None for the last
        """

        ppg_out = self.ppg(correlation)

        prompts = self.prompt_encoder(
            ppg_out["points"],
            ppg_out["point_labels"],
            ppg_out["masks"],
        )

        if self.sam_bypass == "no_prompts":
            prompts = {
                **prompts,
                "sparse": torch.zeros_like(prompts["sparse"]),
                "dense": torch.zeros_like(prompts["dense"]),
            }

        # VLF image input: F'_v, or one map per class (per_class_vlf)
        vlf_vision = None

        if self.sam_bypass == "no_sam":
            refined_vision = vision_features
        elif self.sam_per_class_vlf:
            refined_vision, vlf_vision = (
                self.sam_blocks[index].forward_per_class(
                    vision_features,
                    prompts["sparse"],
                    prompts["dense"],
                    prompts["dense_pe"],
                )
            )
        else:
            refined_vision = self.sam_blocks[index](
                vision_features,
                prompts["sparse"],
                prompts["dense"],
                prompts["dense_pe"],
            )

        if vlf_vision is None:
            vlf_vision = refined_vision

        out = {
            "ppg": ppg_out,
            "prompts": prompts,
            "vision_features": refined_vision,
        }

        if stop_after_sam:
            return out

        embedding = self.vlf_blocks[index](
            correlation,
            vlf_vision,
            text_features,
        )

        next_correlation = None

        if index < len(self.correlation_heads):

            batch_size, num_classes, channels, height, width = (
                embedding.shape
            )

            delta = self.correlation_heads[index](
                embedding.reshape(
                    batch_size * num_classes, channels, height, width,
                )
            ).view(batch_size, num_classes, height, width)

            next_correlation = correlation + delta

        out["correlation_embedding"] = embedding
        out["next_correlation"] = next_correlation

        return out

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    def forward(
        self,
        images: torch.Tensor,
        class_names: Sequence[str],
    ) -> Dict[str, object]:
        """
        Parameters
        ----------
        images : Tensor
            CLIP-normalized [B, 3, image_size, image_size].

        class_names : sequence[str]
            Candidate classes (any list, any length).

        Returns
        -------
        dict
            logits        [B, Nc, 4H, 4W] mask logits (decoder output)
            correlations  list of the N C_v&l maps fed to each block

        Per-block intermediates (prompts, C'_v&l) are not kept, so they
        do not stay in memory at eval time; use esc_block to inspect
        them.
        """

        encoded = self.encode(images, class_names)

        F_v = encoded["vision_features"]
        F_l = encoded["text_features"]
        C_vl = encoded["correlation"]

        correlations: List[torch.Tensor] = []

        embedding = None

        for index in range(self.num_blocks):

            correlations.append(C_vl)

            out = self.esc_block(index, F_v, C_vl, F_l)

            F_v = out["vision_features"]
            embedding = out["correlation_embedding"]

            if out["next_correlation"] is not None:
                C_vl = out["next_correlation"]

        logits = self.decoder(embedding, encoded["skips"])

        return {
            "logits": logits,
            "correlations": correlations,
        }

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        class_names: Sequence[str],
        output_size: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """
        Per-pixel class index [B, H_out, W_out] (default: input size).
        """

        logits = self.forward(images, class_names)["logits"]

        output_size = (
            tuple(images.shape[-2:])
            if output_size is None
            else tuple(output_size)
        )

        logits = F.interpolate(
            logits,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )

        return logits.argmax(dim=1)

    # -----------------------------------------------------------------
    # Optimizer parameter groups (paper Sec. 4.3)
    # -----------------------------------------------------------------

    def pretrained_parameters(self) -> List[nn.Parameter]:
        """
        Trainable parameters that come from pretrained models:
        CLIP attention layers, SAM prompt encoder, SAM two-way blocks.
        """

        params = [
            p for p in self.clip_encoder.parameters()
            if p.requires_grad
        ]

        params += list(self.prompt_encoder.parameters())

        for block in self.sam_blocks:
            params += list(block.two_way.parameters())

        return params

    def parameter_groups(
        self,
        lr_pretrained: float = 2e-6,
        lr_new: float = 2e-4,
    ) -> List[Dict[str, object]]:
        """
        AdamW parameter groups: 2e-6 for CLIP + SAM, 2e-4 for the rest
        (paper Sec. 4.3).
        """

        pretrained = self.pretrained_parameters()
        pretrained_ids = {id(p) for p in pretrained}

        new = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in pretrained_ids
        ]

        return [
            {"params": pretrained, "lr": lr_pretrained, "name": "pretrained"},
            {"params": new, "lr": lr_new, "name": "new"},
        ]

    def build_optimizer(
        self,
        lr_pretrained: float = 2e-6,
        lr_new: float = 2e-4,
    ) -> torch.optim.Optimizer:
        """
        AdamW (paper Sec. 4.3). Weight decay is not given in the paper,
        so PyTorch's AdamW default is used.
        """

        return torch.optim.AdamW(
            self.parameter_groups(lr_pretrained, lr_new)
        )
