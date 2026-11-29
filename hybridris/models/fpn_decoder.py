"""Shared top-down Visual FPN Pixel Decoder with C2 skip and 2D CoordConv (Zero-Copy)."""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hybridris.utils.packed_ops import build_2d_coord_grid


class _ConvGNSiLU(nn.Module):
    """Conv2d -> GroupNorm -> SiLU refinement block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        num_groups: int = 32,
    ) -> None:
        super().__init__()
        groups = min(int(num_groups), int(out_channels))
        while out_channels % groups != 0 and groups > 1:
            groups -= 1
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        self.norm = nn.GroupNorm(groups, out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class SharedVisualFPNDecoder(nn.Module):
    """
    Pure visual FPN fusing C5 -> C4 -> C3 -> (H/4, W/4) + C2 lateral + 2D CoordConv.

    Runs strictly once per image (B_img) without duplicating feature maps across N queries.
    """

    def __init__(
        self,
        in_channels: Tuple[int, int, int, int] = (256, 512, 1024, 2048),
        fpn_dim: int = 256,
        use_c2_skip: bool = True,
        num_groups: int = 32,
    ) -> None:
        super().__init__()
        c2_ch, c3_ch, c4_ch, c5_ch = [int(c) for c in in_channels]
        self.fpn_dim = int(fpn_dim)
        self.use_c2_skip = bool(use_c2_skip)

        self.lat_c5 = nn.Conv2d(c5_ch, self.fpn_dim, kernel_size=1, bias=False)
        self.lat_c4 = nn.Conv2d(c4_ch, self.fpn_dim, kernel_size=1, bias=False)
        self.lat_c3 = nn.Conv2d(c3_ch, self.fpn_dim, kernel_size=1, bias=False)
        self.lat_c2 = nn.Conv2d(c2_ch, self.fpn_dim, kernel_size=1, bias=False) if self.use_c2_skip else None

        self.smooth_p4 = _ConvGNSiLU(self.fpn_dim, self.fpn_dim, num_groups=num_groups)
        self.smooth_p3 = _ConvGNSiLU(self.fpn_dim, self.fpn_dim, num_groups=num_groups)
        self.coord_fuse = _ConvGNSiLU(self.fpn_dim + 2, self.fpn_dim, num_groups=num_groups)
        self.out_proj = nn.Conv2d(self.fpn_dim, self.fpn_dim, kernel_size=1, bias=False)

    def forward(self, feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        c2, c3, c4, c5 = feats["c2"], feats["c3"], feats["c4"], feats["c5"]
        work_dtype = self.lat_c5.weight.dtype

        p5 = self.lat_c5(c5.to(dtype=work_dtype))
        p4 = self.lat_c4(c4.to(dtype=work_dtype)) + F.interpolate(
            p5, size=c4.shape[-2:], mode="bilinear", align_corners=False
        )
        p4 = self.smooth_p4(p4)

        p3 = self.lat_c3(c3.to(dtype=work_dtype)) + F.interpolate(
            p4, size=c3.shape[-2:], mode="bilinear", align_corners=False
        )
        p3 = self.smooth_p3(p3)

        target_hw = c2.shape[-2:]
        p2 = F.interpolate(p3, size=target_hw, mode="bilinear", align_corners=False)
        if self.lat_c2 is not None:
            p2 = p2 + self.lat_c2(c2.to(dtype=work_dtype))

        coords = build_2d_coord_grid(
            batch_size=p2.shape[0],
            height=target_hw[0],
            width=target_hw[1],
            device=p2.device,
            dtype=p2.dtype,
        )
        fused = self.coord_fuse(torch.cat((p2, coords), dim=1))
        return self.out_proj(fused)


__all__ = ["SharedVisualFPNDecoder"]
