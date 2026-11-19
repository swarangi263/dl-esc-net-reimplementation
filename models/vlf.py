"""
Vision-Language Fusion (VLF) module for ESC-Net.

Paper:
    Section 3.5 - Vision-Language Fusion Module, Figure 4

VLF refines the correlation map using the SAM-refined image feature
F'_v (image guidance) and the CLIP text feature F_l (text guidance).

    (a) Vision attention (per class n, all classes batched):

        C^n_e = Conv1x1(C^n_v&l)                    [W, H, W]
        x     = [C^n_e ; F'_v]                      concat, [W+C, H, W]
        C^n_v = Swin-style transformer block(x)     [W, H, W]

    (b) Language attention (per pixel, across classes):

        queries = C^n_v (one token per class)
        keys / values = F_l (one token per class)
        linear attention [Katharopoulos et al. 2020],
        NO positional embedding -> order-agnostic, any number of
        classes Nc

    output: C'_v&l                                  [Nc, W, H, W]

    C = CLIP width, W = VLF width (vlf.dim, default C).

Both blocks follow Figure 4: Norm -> MHA -> Norm -> FFN (pre-norm,
with residual connections, as in Swin).

Implementation choices not fixed by the paper (see 03_README_VLF.md):

    - window size 7 (Swin default), zero-padding to a multiple of 7
      (21x21 needs none, 24x24 is padded to 28x28) and padded keys
      masked out
    - windows are shifted by 3 in every second ESC block, so the
      4 ESC blocks form two Swin W-MSA / SW-MSA pairs
    - Swin relative position bias inside each window
    - VLF width W (vlf.dim; default C). C^n_e, the attention blocks
      and C'_v&l have width W; F'_v and F_l keep the CLIP width C
    - head dimension 64 (CLIP's head dimension): W / 64 heads
    - FFN hidden size 4 * W, GELU (Swin / ViT default)
    - a linear layer maps the (W + C) concatenation to W before
      attention
    - classes are processed in chunks (class_chunk_size), optionally
      with gradient checkpointing, to bound memory for large Nc; the
      output is unchanged (models/chunking.py)
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.chunking import run_class_chunks


DEFAULT_WINDOW_SIZE = 7
DEFAULT_HEAD_DIM = 64
DEFAULT_MLP_RATIO = 4.0

MASK_VALUE = -100.0


# ---------------------------------------------------------------------
# Window helpers
# ---------------------------------------------------------------------

def window_partition(
    x: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    """
    [B, H, W, C] -> [B, nW, ws*ws, C]   (H, W multiples of ws)
    """

    batch_size, height, width, channels = x.shape

    x = x.view(
        batch_size,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
        channels,
    )

    return x.permute(0, 1, 3, 2, 4, 5).reshape(
        batch_size,
        -1,
        window_size * window_size,
        channels,
    )


def window_reverse(
    windows: torch.Tensor,
    window_size: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """
    [B, nW, ws*ws, C] -> [B, H, W, C]
    """

    batch_size = windows.shape[0]
    channels = windows.shape[-1]

    x = windows.view(
        batch_size,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        channels,
    )

    return x.permute(0, 1, 3, 2, 4, 5).reshape(
        batch_size,
        height,
        width,
        channels,
    )


def build_window_mask(
    height: int,
    width: int,
    padded_height: int,
    padded_width: int,
    window_size: int,
    shift_size: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Additive attention mask for (shifted) windows over a padded grid.

    Blocks attention
        - between regions that are only adjacent because of the cyclic
          shift (standard Swin SW-MSA mask)
        - to padded key positions

    Returns
    -------
    mask : Tensor
        [nW, ws*ws, ws*ws], 0 or MASK_VALUE.
    """

    region = torch.zeros(
        1, padded_height, padded_width, 1,
        device=device,
    )

    if shift_size > 0:

        slices = (
            slice(0, -window_size),
            slice(-window_size, -shift_size),
            slice(-shift_size, None),
        )

        count = 0

        for h_slice in slices:
            for w_slice in slices:
                region[:, h_slice, w_slice, :] = count
                count += 1

    valid = torch.zeros(
        1, padded_height, padded_width, 1,
        device=device,
    )

    valid[:, :height, :width, :] = 1.0

    if shift_size > 0:
        valid = torch.roll(
            valid,
            shifts=(-shift_size, -shift_size),
            dims=(1, 2),
        )

    # [nW, N]
    region = window_partition(region, window_size)[0, ..., 0]
    valid = window_partition(valid, window_size)[0, ..., 0]

    mask = (
        region.unsqueeze(1) != region.unsqueeze(2)
    ).float() * MASK_VALUE

    mask = mask + (1.0 - valid).unsqueeze(1) * MASK_VALUE

    return mask


# ---------------------------------------------------------------------
# Vision attention, Figure 4 (a)
# ---------------------------------------------------------------------

class WindowAttention(nn.Module):
    """
    Multi-head self-attention inside non-overlapping windows, with the
    Swin relative position bias.
    """

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
    ):
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"dim {dim} not divisible by num_heads {num_heads}"
            )

        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )

        nn.init.trunc_normal_(
            self.relative_position_bias_table,
            std=0.02,
        )

        coords = torch.stack(
            torch.meshgrid(
                torch.arange(window_size),
                torch.arange(window_size),
                indexing="ij",
            )
        ).flatten(1)

        relative = (
            coords[:, :, None] - coords[:, None, :]
        ).permute(1, 2, 0) + (window_size - 1)

        index = (
            relative[..., 0] * (2 * window_size - 1)
            + relative[..., 1]
        )

        self.register_buffer(
            "relative_position_index",
            index,
            persistent=False,
        )

    def relative_position_bias(self) -> torch.Tensor:
        """
        [heads, N, N]
        """

        num_tokens = self.window_size * self.window_size

        bias = self.relative_position_bias_table[
            self.relative_position_index.reshape(-1)
        ]

        return bias.view(
            num_tokens,
            num_tokens,
            self.num_heads,
        ).permute(2, 0, 1)

    def forward(
        self,
        windows: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        windows : [B, nW, N, C]
        mask    : [nW, N, N] additive, optional

        returns : [B, nW, N, C]
        """

        batch_size, num_windows, num_tokens, channels = windows.shape

        qkv = self.qkv(windows).view(
            batch_size,
            num_windows,
            num_tokens,
            3,
            self.num_heads,
            channels // self.num_heads,
        ).permute(3, 0, 1, 4, 2, 5)

        # each [B, nW, heads, N, d]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)

        attn = attn + self.relative_position_bias()

        if mask is not None:
            attn = attn + mask.unsqueeze(1)

        attn = attn.softmax(dim=-1)

        out = (attn @ v).permute(0, 1, 3, 2, 4).reshape(
            batch_size,
            num_windows,
            num_tokens,
            channels,
        )

        return self.proj(out)


class FeedForward(nn.Module):

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = DEFAULT_MLP_RATIO,
    ):
        super().__init__()

        hidden = int(dim * mlp_ratio)

        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return self.net(x)


class VisionAttentionBlock(nn.Module):
    """
    Figure 4 (a): concat -> Norm -> window MHA -> Norm -> FFN.

    Input  [B, H, W, in_dim]
    Output [B, H, W, dim]
    """

    def __init__(
        self,
        in_dim: int,
        dim: int,
        num_heads: int,
        window_size: int = DEFAULT_WINDOW_SIZE,
        shift: bool = False,
        mlp_ratio: float = DEFAULT_MLP_RATIO,
    ):
        super().__init__()

        self.window_size = window_size
        self.shift = shift

        self.input_proj = nn.Linear(in_dim, dim)

        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm1 = nn.LayerNorm(dim)

        self.ffn = FeedForward(dim, mlp_ratio)
        self.norm2 = nn.LayerNorm(dim)

    def window_attention(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        _, height, width, _ = x.shape

        ws = self.window_size

        # Swin: no shift when everything fits in a single window.
        shift_size = (
            ws // 2
            if self.shift and (height > ws or width > ws)
            else 0
        )

        pad_h = (ws - height % ws) % ws
        pad_w = (ws - width % ws) % ws

        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))

        padded_h, padded_w = height + pad_h, width + pad_w

        if shift_size > 0:
            x = torch.roll(
                x,
                shifts=(-shift_size, -shift_size),
                dims=(1, 2),
            )

        mask = None

        if shift_size > 0 or pad_h > 0 or pad_w > 0:
            mask = build_window_mask(
                height,
                width,
                padded_h,
                padded_w,
                ws,
                shift_size,
                x.device,
            ).to(x.dtype)

        windows = self.attn(
            window_partition(x, ws),
            mask,
        )

        x = window_reverse(windows, ws, padded_h, padded_w)

        if shift_size > 0:
            x = torch.roll(
                x,
                shifts=(shift_size, shift_size),
                dims=(1, 2),
            )

        return x[:, :height, :width, :].contiguous()

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        x = self.input_proj(x)

        x = x + self.window_attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


# ---------------------------------------------------------------------
# Language attention, Figure 4 (b)
# ---------------------------------------------------------------------

class LinearCrossAttention(nn.Module):
    """
    Linear attention [Katharopoulos et al. 2020] with feature map
    phi(x) = elu(x) + 1, queries from the correlation embedding and
    keys / values from the text features. No positional embedding.

        out_n = phi(q_n)^T (sum_m phi(k_m) v_m^T)
                / (phi(q_n)^T sum_m phi(k_m))

    Because keys / values are the Nc text features, they are shared
    by every pixel and image; the key-value summary is computed once.
    """

    def __init__(
        self,
        dim: int,
        text_dim: int,
        num_heads: int,
        eps: float = 1e-6,
    ):
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"dim {dim} not divisible by num_heads {num_heads}"
            )

        self.num_heads = num_heads
        self.eps = eps

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(text_dim, dim)
        self.v_proj = nn.Linear(text_dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(
        self,
        queries: torch.Tensor,
        text: torch.Tensor,
    ) -> torch.Tensor:
        """
        queries : [M, Nc, C]   (M = B * H * W)
        text    : [Nc_text, Ct]

        returns : [M, Nc, C]
        """

        num_queries, num_classes, channels = queries.shape

        heads = self.num_heads
        head_dim = channels // heads

        q = F.elu(self.q_proj(queries)) + 1.0
        q = q.view(num_queries, num_classes, heads, head_dim)

        k = F.elu(self.k_proj(text)) + 1.0
        k = k.view(-1, heads, head_dim)

        v = self.v_proj(text).view(-1, heads, head_dim)

        # [heads, d, d] and [heads, d]
        kv = torch.einsum("mhd,mhe->hde", k, v)
        k_sum = k.sum(dim=0)

        numerator = torch.einsum("bnhd,hde->bnhe", q, kv)
        denominator = torch.einsum("bnhd,hd->bnh", q, k_sum)

        out = numerator / (denominator.unsqueeze(-1) + self.eps)

        return self.out_proj(
            out.reshape(num_queries, num_classes, channels)
        )


class LanguageAttentionBlock(nn.Module):
    """
    Figure 4 (b): Norm -> linear cross-attention -> Norm -> FFN.
    """

    def __init__(
        self,
        dim: int,
        text_dim: int,
        num_heads: int,
        mlp_ratio: float = DEFAULT_MLP_RATIO,
    ):
        super().__init__()

        self.attn = LinearCrossAttention(dim, text_dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)

        self.ffn = FeedForward(dim, mlp_ratio)
        self.norm2 = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
    ) -> torch.Tensor:

        x = x + self.attn(self.norm1(x), text)
        x = x + self.ffn(self.norm2(x))

        return x


# ---------------------------------------------------------------------
# VLF
# ---------------------------------------------------------------------

class VisionLanguageFusion(nn.Module):
    """
    ESC-Net Vision-Language Fusion block.

    Parameters
    ----------
    dim : int
        W, the VLF width (width of C'_v&l).

    vision_dim : int, optional
        Width of F'_v. Defaults to dim.

    text_dim : int, optional
        Width of F_l. Defaults to vision_dim (CLIP joint space).

    num_heads : int, optional
        Defaults to dim // 64.

    window_size : int
        Swin window size for the vision attention.

    shift : bool
        Use shifted windows (Swin SW-MSA) in this block.

    mlp_ratio : float
        FFN hidden size = mlp_ratio * dim.

    corr_kernel : int
        Kernel size of the correlation embedding conv (odd, "same"
        padding). 1 = all runs up to M; 7 = CAT-Seg.

    guidance_dim : int, optional
        If set, F'_v (3x3 conv + ReLU) and F_l (linear + ReLU) are
        projected to this width before the VLF, as CAT-Seg does for
        its appearance / text guidance. None = use them at full width.

    class_chunk_size : int, optional
        Classes per call (memory only, same output). None = all.

    checkpoint_chunks : bool
        Recompute each class chunk in the backward pass instead of
        storing its activations. Only active in training mode.
    """

    def __init__(
        self,
        dim: int,
        vision_dim: Optional[int] = None,
        text_dim: Optional[int] = None,
        num_heads: Optional[int] = None,
        window_size: int = DEFAULT_WINDOW_SIZE,
        shift: bool = False,
        mlp_ratio: float = DEFAULT_MLP_RATIO,
        corr_kernel: int = 1,
        guidance_dim: Optional[int] = None,
        class_chunk_size: Optional[int] = 16,
        checkpoint_chunks: bool = False,
    ):
        super().__init__()

        if corr_kernel < 1 or corr_kernel % 2 == 0:
            raise ValueError(
                f"corr_kernel must be a positive odd number, got {corr_kernel}."
            )

        vision_dim = dim if vision_dim is None else vision_dim
        text_dim = vision_dim if text_dim is None else text_dim
        num_heads = dim // DEFAULT_HEAD_DIM if num_heads is None else num_heads

        self.dim = dim
        self.vision_dim = vision_dim
        self.class_chunk_size = class_chunk_size
        self.checkpoint_chunks = checkpoint_chunks

        # Figure 4 (a) "Conv": C^n_v&l [1, H, W] -> C^n_e [W, H, W].
        # Kernel size not in the paper; CAT-Seg uses 7x7.
        self.corr_embed = nn.Conv2d(
            1, dim, kernel_size=corr_kernel, padding=corr_kernel // 2,
        )

        # [not in paper, CAT-Seg guidance projections] F'_v and F_l
        # projected to guidance_dim. CAT-Seg projects once for all
        # layers; here every block has its own, since F'_v changes
        # from block to block.
        if guidance_dim is None:
            self.vision_guidance = None
            self.text_guidance = None
            guided_vision_dim = vision_dim
            guided_text_dim = text_dim
        else:
            self.vision_guidance = nn.Sequential(
                nn.Conv2d(vision_dim, guidance_dim, kernel_size=3, padding=1),
                nn.ReLU(),
            )
            self.text_guidance = nn.Sequential(
                nn.Linear(text_dim, guidance_dim),
                nn.ReLU(),
            )
            guided_vision_dim = guidance_dim
            guided_text_dim = guidance_dim

        self.guided_vision_dim = guided_vision_dim

        self.vision_block = VisionAttentionBlock(
            in_dim=dim + guided_vision_dim,
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            shift=shift,
            mlp_ratio=mlp_ratio,
        )

        self.language_block = LanguageAttentionBlock(
            dim=dim,
            text_dim=guided_text_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
        )

    def forward(
        self,
        correlation: torch.Tensor,
        vision_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        correlation : Tensor
            C_v&l, [B, Nc, H, W].

        vision_features : Tensor
            F'_v from the SAM block, [B, C, H, W], shared by all
            classes; or [B, Nc, C, H, W], one map per class
            (sam_block.per_class_vlf).

        text_features : Tensor
            F_l, [Nc, C].

        Returns
        -------
        refined : Tensor
            C'_v&l, [B, Nc, W, H, W] (W = dim).
        """

        num_classes = correlation.shape[1]

        per_class_vision = vision_features.dim() == 5

        if vision_features.shape[-3] != self.vision_dim:
            raise ValueError(
                f"Expected F'_v with {self.vision_dim} channels, "
                f"got {vision_features.shape[-3]}."
            )

        if per_class_vision and vision_features.shape[1] != num_classes:
            raise ValueError(
                f"{vision_features.shape[1]} per-class F'_v maps for "
                f"{num_classes} correlation maps."
            )

        if text_features.shape[0] != num_classes:
            raise ValueError(
                f"{text_features.shape[0]} text features for "
                f"{num_classes} correlation maps."
            )

        # Projected once here: shared by every class chunk.
        if self.text_guidance is not None:
            text_features = self.text_guidance(text_features)

        if self.vision_guidance is not None and not per_class_vision:
            vision_features = self.vision_guidance(vision_features)

        # Classes are independent here: in (b) the keys / values are
        # F_l only. Every chunk therefore gets the FULL F_l, and the
        # chunked result equals the unchunked one.
        if per_class_vision:
            return run_class_chunks(
                self._fuse,
                (correlation, vision_features),
                text_features,
                chunk_size=self.class_chunk_size,
                use_checkpoint=self.checkpoint_chunks and self.training,
            )

        return run_class_chunks(
            self._fuse,
            correlation,
            vision_features,
            text_features,
            chunk_size=self.class_chunk_size,
            use_checkpoint=self.checkpoint_chunks and self.training,
        )

    def _fuse(
        self,
        correlation: torch.Tensor,
        vision_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        VLF for one chunk of classes.

        correlation     [B, n, H, W]   chunk of C_v&l
        vision_features [B, C, H, W]   F'_v, or [B, n, C, H, W] per class
        text_features   [Nc, C]        full F_l (keys / values)

        returns         [B, n, W, H, W]   (W = self.dim)
        """

        batch_size, num_classes, height, width = correlation.shape
        channels = self.dim
        # -------------------------------------------------------------
        # (a) image guidance, one problem per (b, n)
        # -------------------------------------------------------------

        embedded = self.corr_embed(
            correlation.reshape(
                batch_size * num_classes, 1, height, width,
            )
        )

        if vision_features.dim() == 4:
            # Shared F'_v, already projected in forward().
            vision = vision_features.unsqueeze(1).expand(
                -1, num_classes, -1, -1, -1,
            ).reshape(
                batch_size * num_classes, self.guided_vision_dim,
                height, width,
            )
        else:
            vision = vision_features.reshape(
                batch_size * num_classes, self.vision_dim, height, width,
            )

            if self.vision_guidance is not None:
                vision = self.vision_guidance(vision)

        # [B*Nc, H, W, W + C] (C = guidance_dim if projected)
        x = torch.cat([embedded, vision], dim=1).permute(0, 2, 3, 1)

        # [B*Nc, H, W, W]
        x = self.vision_block(x)

        # -------------------------------------------------------------
        # (b) text guidance, one problem per (b, pixel), across classes
        #
        # [B, Nc, H, W, C] -> [B*H*W, Nc, C]
        # -------------------------------------------------------------

        x = x.view(
            batch_size, num_classes, height, width, channels,
        ).permute(0, 2, 3, 1, 4).reshape(
            batch_size * height * width, num_classes, channels,
        )

        x = self.language_block(x, text_features)

        # [B, Nc, C, H, W]
        return x.view(
            batch_size, height, width, num_classes, channels,
        ).permute(0, 3, 4, 1, 2).contiguous()
