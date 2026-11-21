"""
CLIP image and text encoders for ESC-Net (paper Sec. 3.1, 3.2), on
OpenAI's CLIP implementation.

    F_v  spatial image feature [B, C, Hf, Wf] (patch tokens, CLS dropped)
    F_l  text feature [Nc, C], one prompt per class

[not in paper, CAT-Seg] the last vision block runs on the value path
only (dense CLIP) and only the attention Q/V weights are fine-tuned.
"""

from typing import List, Sequence

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Prompt as in the paper's Fig. 2 ("A photo of a {person}").
DEFAULT_PROMPT_TEMPLATE = "A photo of a {}"


def _value_path_block(block, x: torch.Tensor) -> torch.Tensor:
    """
    Last ViT block without attention [not in paper, CAT-Seg dense
    CLIP, third_party/model_vpt.py forward_dense]: each token takes its
    own value (V rows of in_proj, then out_proj), the CLS token is the
    residual, then the MLP as usual.

    x : [L, B, width]
    """

    attn = block.attn
    width = x.shape[-1]

    v = F.linear(
        block.ln_1(x),
        attn.in_proj_weight[2 * width :],
        attn.in_proj_bias[2 * width :],
    )

    v = attn.out_proj(v) + x[:1]

    return v + block.mlp(block.ln_2(v))


class ESCNetCLIPEncoder(nn.Module):
    """
    OpenAI CLIP wrapper.

    Parameters
    ----------
    model_name : str
        "ViT-B/16", "ViT-L/14" or "ViT-L/14@336px".

    prompt_template : str
        Class name -> text prompt.

    fine_tune_attention : bool
        Fine-tune the attention layers of CLIP's image and text
        encoders (paper Sec. 4.3), as CAT-Seg does: Q and V projection
        weights only (see enable_attention_finetuning).

    dense_last_layer : bool
        Run the last vision block on the value path only (CAT-Seg dense
        CLIP, see _value_path_block). ESC-Net always uses True; False =
        the standard block, for the plain-CLIP scripts.
    """

    def __init__(
        self,
        model_name: str = "ViT-B/16",
        device: str = "cpu",
        prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
        fine_tune_attention: bool = False,
        dense_last_layer: bool = False,
    ):
        super().__init__()

        self.model_name = model_name
        self.prompt_template = prompt_template
        self.dense_last_layer = dense_last_layer

        self.model, _ = clip.load(model_name, device=device, jit=False)

        self.device = next(self.model.parameters()).device

        if fine_tune_attention:
            self.enable_attention_finetuning()

    # Text

    def build_prompts(self, class_names: Sequence[str]) -> List[str]:
        """["person", "road"] -> ["A photo of a person", "A photo of a road"]"""

        if len(class_names) == 0:
            raise ValueError("class_names must contain at least one class.")

        prompts = [
            self.prompt_template.format(class_name)
            for class_name in class_names
        ]

        return prompts

    def encode_text(
        self, class_names: Sequence[str], normalize: bool = True
    ) -> torch.Tensor:
        """
        F_l, [Nc, C] (the paper writes [C, Nc]); L2-normalised if
        normalize.
        """

        prompts = self.build_prompts(class_names)

        tokens = clip.tokenize(prompts, truncate=True).to(self.device)

        text_features = self.model.encode_text(tokens)

        text_features = text_features.float()

        if normalize:
            text_features = F.normalize(text_features, p=2, dim=-1)

        return text_features

    # Image

    def _interpolate_visual_positional_embedding(
        self,
        grid_h: int,
        grid_w: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """
        CLIP's positional embedding resized to a grid_h x grid_w patch
        grid (e.g. ViT-B/16: 14x14 at 224 -> 21x21 at 336). The CLS
        position is kept, the patch positions are interpolated
        bicubically.

        Returns [1 + grid_h * grid_w, width].
        """

        visual = self.model.visual

        pos_embed = visual.positional_embedding

        cls_pos = pos_embed[:1]

        spatial_pos = pos_embed[1:]

        num_pretrained_patches = spatial_pos.shape[0]

        pretrained_grid = int(math.sqrt(num_pretrained_patches))

        if pretrained_grid * pretrained_grid != num_pretrained_patches:
            raise ValueError(
                "CLIP visual positional embeddings do not "
                "form a square spatial grid. "
                f"Found {num_pretrained_patches} patches."
            )

        if pretrained_grid == grid_h and pretrained_grid == grid_w:
            return pos_embed.to(device=device, dtype=dtype)

        # [H*W, C] -> [1, C, H, W]
        spatial_pos = spatial_pos.reshape(pretrained_grid, pretrained_grid, -1)

        spatial_pos = spatial_pos.permute(2, 0, 1).unsqueeze(0)

        original_dtype = spatial_pos.dtype

        spatial_pos = F.interpolate(
            spatial_pos.float(),
            size=(grid_h, grid_w),
            mode="bicubic",
            align_corners=False,
        )

        # [1, C, H, W] -> [H*W, C]
        spatial_pos = spatial_pos.squeeze(0).permute(1, 2, 0)

        spatial_pos = spatial_pos.reshape(grid_h * grid_w, -1)

        spatial_pos = spatial_pos.to(dtype=original_dtype)

        pos_embed = torch.cat([cls_pos, spatial_pos], dim=0)

        return pos_embed.to(device=device, dtype=dtype)

    def _encode_image_tokens(
        self,
        images: torch.Tensor,
        normalize: bool = False,
        intermediate_layers: Sequence[int] = (),
    ):
        """
        Run the CLIP ViT and keep every token, not just CLS.

        images : [B, 3, H, W], CLIP-normalised.

        intermediate_layers : 1-based indices of blocks whose output
            tokens are also returned (transformer width, before ln_post
            and the projection); the mask decoder's skips (Sec. 3.6).

        Returns
        -------
        dense_features : [B, 1 + Hf*Wf, C], token 0 = CLS; ln_post and
            the joint-space projection applied to every token.

        intermediates : one [B, 1 + Hf*Wf, width] per requested layer.
        """

        if images.ndim != 4:
            raise ValueError(
                "Expected images with shape [B,3,H,W], "
                f"got {tuple(images.shape)}"
            )

        if images.shape[1] != 3:
            raise ValueError(
                "Expected 3-channel RGB input, "
                f"got {images.shape[1]} channels."
            )

        visual = self.model.visual

        x = images.to(dtype=visual.conv1.weight.dtype, device=self.device)

        # Patch embedding: [B, 3, H, W] -> [B, width, Hf, Wf]
        x = visual.conv1(x)

        batch_size = x.shape[0]

        grid_h = x.shape[-2]
        grid_w = x.shape[-1]

        visual_width = x.shape[1]

        # [B, width, Hf, Wf] -> [B, Hf*Wf, width]
        x = x.reshape(batch_size, visual_width, grid_h * grid_w)

        x = x.permute(0, 2, 1)

        cls_token = visual.class_embedding.to(device=x.device, dtype=x.dtype)

        cls_token = cls_token + torch.zeros(
            batch_size, 1, visual_width, dtype=x.dtype, device=x.device
        )

        x = torch.cat([cls_token, x], dim=1)

        positional_embedding = self._interpolate_visual_positional_embedding(
            grid_h=grid_h, grid_w=grid_w, dtype=x.dtype, device=x.device
        )

        x = x + positional_embedding.unsqueeze(0)

        x = visual.ln_pre(x)

        # CLIP's transformer is sequence-first: [L, B, width]
        x = x.permute(1, 0, 2)

        # Blocks one by one (= visual.transformer(x)) to capture the
        # intermediate outputs.
        resblocks = visual.transformer.resblocks

        for layer_idx in intermediate_layers:
            if not 1 <= layer_idx <= len(resblocks):
                raise ValueError(
                    f"intermediate layer {layer_idx} outside "
                    f"1..{len(resblocks)}"
                )

        captured = {}

        for layer_idx, block in enumerate(resblocks, start=1):

            if self.dense_last_layer and layer_idx == len(resblocks):
                x = _value_path_block(block, x)
            else:
                x = block(x)

            if layer_idx in intermediate_layers:
                captured[layer_idx] = x.permute(1, 0, 2).float()

        intermediates = [
            captured[layer_idx] for layer_idx in intermediate_layers
        ]

        x = x.permute(1, 0, 2)

        # CLIP applies ln_post and the projection to CLS only; here to
        # every token, so patch features live in the text space.
        x = visual.ln_post(x)

        if visual.proj is not None:
            x = x @ visual.proj

        x = x.float()

        if normalize:
            x = F.normalize(x, p=2, dim=-1)

        return x, intermediates

    def encode_image_multilevel(
        self,
        images: torch.Tensor,
        intermediate_layers: Sequence[int],
        normalize: bool = True,
    ):
        """
        F_v [B, C, Hf, Wf] and one [B, width, Hf, Wf] map per requested
        layer (width 768 for ViT-B/16, 1024 for ViT-L/14).
        """

        dense_features, intermediates = self._encode_image_tokens(
            images,
            normalize=normalize,
            intermediate_layers=tuple(intermediate_layers),
        )

        patch_size = self.model.visual.conv1.kernel_size[0]

        grid_h = images.shape[-2] // patch_size
        grid_w = images.shape[-1] // patch_size

        def to_map(tokens):
            # Drop CLS, [B, Hf*Wf, D] -> [B, D, Hf, Wf]
            return (
                tokens[:, 1:, :]
                .reshape(tokens.shape[0], grid_h, grid_w, -1)
                .permute(0, 3, 1, 2)
                .contiguous()
            )

        F_v = to_map(dense_features)

        intermediate_maps = [to_map(tokens) for tokens in intermediates]

        return F_v, intermediate_maps

    @property
    def num_vision_layers(self) -> int:
        return len(self.model.visual.transformer.resblocks)

    @property
    def vision_width(self) -> int:
        return self.model.visual.conv1.out_channels

    @property
    def embed_dim(self) -> int:
        return self.model.visual.output_dim

    def encode_image_spatial(
        self, images: torch.Tensor, normalize: bool = True
    ) -> torch.Tensor:
        """
        F_v only, [B, C, Hf, Wf] (ViT-B/16 at 336: [B, 512, 21, 21]).
        """

        dense_features, _ = self._encode_image_tokens(
            images, normalize=normalize
        )

        patch_features = dense_features[:, 1:, :]

        batch_size = images.shape[0]

        patch_size = self.model.visual.conv1.kernel_size[0]

        grid_h = images.shape[-2] // patch_size

        grid_w = images.shape[-1] // patch_size

        expected_tokens = grid_h * grid_w

        if patch_features.shape[1] != expected_tokens:
            raise RuntimeError(
                "Unexpected number of CLIP patch tokens. "
                f"Expected {expected_tokens}, "
                f"got {patch_features.shape[1]}."
            )

        patch_features = patch_features.reshape(batch_size, grid_h, grid_w, -1)

        F_v = patch_features.permute(0, 3, 1, 2).contiguous()

        return F_v

    # Trainability

    def freeze_all(self):
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    def enable_attention_finetuning(self):
        """
        [CAT-Seg CLIP_FINETUNE "attention", cat_seg_model.py] Train
        only the Q and V projection weights of every attention layer in
        the image and text encoders. K, the attention biases, out_proj
        and the positional embeddings stay frozen.

        OpenAI CLIP packs Q/K/V into attn.in_proj_weight, so CAT-Seg's
        separate q_proj / v_proj weights are emulated by masking the K
        rows of the gradient.
        """

        self.freeze_all()

        trainable_names = []

        # in_proj_weight = [Q; K; V], shape [3 * D, D]. The K rows get
        # a zero gradient, so Adam never moves them.
        for module_name, module in self.model.named_modules():

            if not isinstance(module, nn.MultiheadAttention):
                continue

            weight = module.in_proj_weight
            dim = module.embed_dim

            mask = torch.ones_like(weight)
            mask[dim : 2 * dim] = 0

            weight.requires_grad = True
            weight.register_hook(lambda grad, mask=mask: grad * mask)

            trainable_names.append(f"{module_name}.in_proj_weight [Q, V]")

        if len(trainable_names) == 0:
            raise RuntimeError(
                "No parameters were enabled for CAT-Seg-style "
                "CLIP fine-tuning."
            )
