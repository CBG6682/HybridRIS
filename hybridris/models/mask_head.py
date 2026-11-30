"""Mask2Former-style Dynamic Mask Head and L2-normalized Contrastive Projections."""

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from hybridris.models.blocks import linear_match_dtype


class DynamicMaskHead(nn.Module):
    """
    Generate per-query dynamic dot-product mask kernels over shared F_vis (Zero-Copy).

    Also produces L2-normalized pixel and text embeddings for Binary Text-Pixel Contrastive Loss.
    """

    def __init__(
        self,
        d_model: int = 512,
        fpn_dim: int = 256,
        con_dim: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.fpn_dim = int(fpn_dim)
        self.con_dim = int(con_dim)

        self.mask_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.fpn_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.fpn_dim, self.fpn_dim + 1),
        )
        self.con_text_proj = nn.Linear(self.d_model, self.con_dim, bias=False)
        self.con_vis_proj = nn.Conv2d(self.fpn_dim, self.con_dim, kernel_size=1, bias=False)

    def _run_mlp(self, t_grounded: torch.Tensor) -> torch.Tensor:
        x = linear_match_dtype(t_grounded, self.mask_mlp[0])
        x = self.mask_mlp[1](x)
        return linear_match_dtype(x, self.mask_mlp[2])

    def forward(
        self,
        f_vis: torch.Tensor,
        t_grounded: torch.Tensor,
        query_to_img_idx: torch.Tensor,
        zero_copy: bool = True,
        queries_per_image: Optional[Sequence[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        head_dtype = self.mask_mlp[0].weight.dtype
        t_in = t_grounded.to(dtype=head_dtype)
        f_in = f_vis.to(dtype=head_dtype)

        dyn_params = self._run_mlp(t_in)
        w_mask = dyn_params[:, :-1]  # (N, C)
        b_mask = dyn_params[:, -1:].to(dtype=w_mask.dtype)  # (N, 1)
        f_mask = f_in.to(dtype=w_mask.dtype)

        b_img = int(f_mask.shape[0])
        n_queries = int(t_in.shape[0])

        if not zero_copy:
            f_vis_dup = f_mask[query_to_img_idx]
            mask_logits = torch.einsum("nc,nchw->nhw", w_mask, f_vis_dup) + b_mask.unsqueeze(-1)
        elif b_img == 1:
            mask_logits = torch.einsum("nc,chw->nhw", w_mask, f_mask[0]) + b_mask.unsqueeze(-1)
        elif queries_per_image is not None and len(queries_per_image) == b_img:
            # Contiguous per-image slice avoids GPU->CPU nonzero sync and feature duplication.
            chunks = []
            offset = 0
            for b_idx, k_cnt in enumerate(queries_per_image):
                k = int(k_cnt)
                w_b = w_mask[offset : offset + k]
                b_b = b_mask[offset : offset + k]
                chunks.append(torch.einsum("kc,chw->khw", w_b, f_mask[b_idx]) + b_b.unsqueeze(-1))
                offset += k
            mask_logits = torch.cat(chunks, dim=0)
        else:
            _, _, h_m, w_m = f_mask.shape
            mask_logits = w_mask.new_empty((n_queries, h_m, w_m))
            for b_idx in range(b_img):
                sel = (query_to_img_idx == b_idx).nonzero(as_tuple=True)[0]
                if sel.numel() > 0:
                    mask_logits[sel] = (
                        torch.einsum("kc,chw->khw", w_mask[sel], f_mask[b_idx])
                        + b_mask[sel].unsqueeze(-1)
                    )

        f_con = f_vis.to(dtype=self.con_vis_proj.weight.dtype)
        vis_con_feat = F.normalize(self.con_vis_proj(f_con).float(), dim=1)
        text_con_feat = F.normalize(linear_match_dtype(t_in, self.con_text_proj).float(), dim=-1)

        return {
            "mask_logits": mask_logits,
            "vis_con_feat": vis_con_feat,
            "text_con_feat": text_con_feat,
        }


__all__ = ["DynamicMaskHead"]
