"""Stage 1 knowledge distillation loss (Masked Token MSE + EOS Cosine Similarity)."""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillLoss(nn.Module):
    """Combined token hidden-state MSE and EOS cosine alignment loss."""

    def __init__(
        self,
        lambda_mse: float = 1.0,
        lambda_cos: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.lambda_mse = float(lambda_mse)
        self.lambda_cos = float(lambda_cos)
        self.eps = float(eps)

    def forward(
        self,
        h_student: torch.Tensor,
        h_teacher: torch.Tensor,
        t_sent_student: torch.Tensor,
        t_sent_teacher: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        mask_b = padding_mask.bool() if padding_mask is not None else None
        h_s = h_student[mask_b] if (mask_b is not None and h_student.dim() == 3) else h_student
        h_t = h_teacher[mask_b] if (mask_b is not None and h_teacher.dim() == 3) else h_teacher

        mse = F.mse_loss(h_s.float(), h_t.float())
        cos_sim = F.cosine_similarity(
            t_sent_student.float(),
            t_sent_teacher.float(),
            dim=-1,
            eps=self.eps,
        ).mean()
        cos_loss = 1.0 - cos_sim
        total = self.lambda_mse * mse + self.lambda_cos * cos_loss

        return {
            "loss": total,
            "mse": mse.detach(),
            "cos": cos_loss.detach(),
            "cos_sim": cos_sim.detach(),
        }


__all__ = ["DistillLoss"]
