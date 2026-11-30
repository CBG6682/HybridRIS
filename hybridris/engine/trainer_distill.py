"""Stage 1 trainer for distilling CLIP Teacher Text Encoder into HybridVarlenTextEncoder."""

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

from hybridris.engine.hf_checkpoint import HFCheckpointManager
from hybridris.losses.distill_loss import DistillLoss
from hybridris.utils.logging import get_logger, get_tqdm
from hybridris.utils.seed import capture_rng_states, restore_rng_states

logger = get_logger(__name__)


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine decay scheduler with linear warmup."""
    total_s = max(1, int(total_steps))
    warmup_s = max(0, min(int(warmup_steps), total_s))

    def lr_lambda(step: int) -> float:
        if warmup_s > 0 and step < warmup_s:
            return max(1e-6, float(step + 1) / float(warmup_s))
        progress = float(step - warmup_s) / float(max(1, total_s - warmup_s))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


class Stage1DistillTrainer:
    """Trainer for Stage 1 Text Encoder Distillation with tqdm logging and HF auto-resume."""

    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module,
        train_loader: Any,
        val_loader: Optional[Any] = None,
        ckpt_manager: Optional[HFCheckpointManager] = None,
        stage_prefix: str = "stage1",
        device: Union[str, torch.device] = "cuda",
        epochs: int = 10,
        lr: float = 5e-4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.05,
        lambda_mse: float = 1.0,
        lambda_cos: float = 1.0,
        max_grad_norm: float = 1.0,
        use_amp: bool = True,
        resume_from_last: bool = True,
        upload_checkpoints: bool = True,
        log_interval: Optional[int] = None,
        history_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.device = torch.device(device)
        self.student = student.to(self.device)
        self.teacher = teacher.to(self.device)
        self.teacher.eval()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.ckpt_manager = ckpt_manager or HFCheckpointManager(enabled=False)
        self.stage_prefix = stage_prefix

        self.epochs = int(epochs)
        self.max_grad_norm = float(max_grad_norm)
        self.amp_enabled = bool(use_amp and self.device.type == "cuda")
        self.resume_from_last = bool(resume_from_last)
        self.upload_checkpoints = bool(upload_checkpoints)
        self.log_interval = log_interval
        self.history_path = Path(history_path) if history_path is not None else None

        self.criterion = DistillLoss(lambda_mse=lambda_mse, lambda_cos=lambda_cos)
        trainable = [p for p in self.student.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

        total_steps = max(1, len(self.train_loader) * self.epochs)
        warmup_steps = int(total_steps * float(warmup_ratio))
        self.scheduler = build_cosine_warmup_scheduler(self.optimizer, total_steps, warmup_steps)
        self.scaler = _make_grad_scaler(enabled=self.amp_enabled)

    def _forward_step(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        ids_padded = batch["input_ids_padded"].to(self.device, non_blocking=True)
        pad_mask = batch["padding_mask"].to(self.device, non_blocking=True)
        ids_packed = batch["input_ids_packed"].to(self.device, non_blocking=True)
        cu_self = batch["cu_seqlens_self"].to(self.device, non_blocking=True)
        max_len = int(batch["max_seqlen_self"])

        with torch.no_grad():
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp_enabled):
                t_out = self.teacher(ids_padded, padding_mask=pad_mask)

        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp_enabled):
            if getattr(self.student, "backend", "kernel") == "pytorch_batched":
                s_out = self.student(input_ids_padded=ids_padded, padding_mask=pad_mask)
                return self.criterion(
                    h_student=s_out["h_padded"],
                    h_teacher=t_out["h_padded"],
                    t_sent_student=s_out["t_sent"],
                    t_sent_teacher=t_out["t_sent"],
                    padding_mask=pad_mask,
                )

            s_out = self.student(
                input_ids_packed=ids_packed,
                cu_seqlens_self=cu_self,
                max_seqlen_self=max_len,
            )
            return self.criterion(
                h_student=s_out["h_packed"],
                h_teacher=t_out["h_packed"],
                t_sent_student=s_out["t_sent"],
                t_sent_teacher=t_out["t_sent"],
            )

    def _write_history(self, history: List[Dict[str, Any]]) -> None:
        if self.history_path is not None:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.history_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(history, indent=2), encoding="utf-8")
            os.replace(tmp, self.history_path)
        self.ckpt_manager.save_json(
            self.stage_prefix,
            "history.json",
            history,
            upload=self.upload_checkpoints,
        )

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.student.train()
        total_loss = 0.0
        total_mse = 0.0
        total_cos = 0.0
        total_sim = 0.0
        steps = 0
        num_steps = max(1, len(self.train_loader))
        eff_log_interval = (
            max(1, num_steps // 10) if self.log_interval is None else max(1, int(self.log_interval))
        )
        epoch_t0 = time.perf_counter()

        tqdm_fn = get_tqdm()
        pbar = tqdm_fn(
            self.train_loader,
            desc=f"Stage1 Epoch {epoch + 1}/{self.epochs} [Train]",
        )
        for batch in pbar:
            t0 = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)
            loss_dict = self._forward_step(batch)
            loss = loss_dict["loss"]

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.student.parameters() if p.requires_grad],
                self.max_grad_norm,
            )
            scale_before = self.scaler.get_scale() if self.amp_enabled else None
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if scale_before is None or self.scaler.get_scale() >= scale_before:
                self.scheduler.step()

            dt = max(1e-6, time.perf_counter() - t0)
            toks = int(batch["input_ids_packed"].numel())

            steps += 1
            total_loss += float(loss.item())
            total_mse += float(loss_dict["mse"].item())
            total_cos += float(loss_dict["cos"].item())
            total_sim += float(loss_dict["cos_sim"].item())
            cur_lr = float(self.optimizer.param_groups[0]["lr"])

            pbar.set_postfix(
                loss=f"{total_loss / steps:.4f}",
                mse=f"{total_mse / steps:.4f}",
                cos=f"{total_cos / steps:.4f}",
                sim=f"{total_sim / steps:.4f}",
                lr=f"{cur_lr:.2e}",
                tok_s=f"{toks / dt:.0f}",
            )

            if steps == 1 or steps % eff_log_interval == 0 or steps == num_steps:
                elapsed = time.perf_counter() - epoch_t0
                eta = (elapsed / steps) * max(0, num_steps - steps)
                pct = 100.0 * float(steps) / float(num_steps)
                logger.info(
                    "Stage1 Ep %d/%d | step %d/%d (%.1f%%) | loss=%.4f mse=%.4f cos=%.4f sim=%.4f lr=%.2e tok/s=%.0f | elapsed=%.0fs eta=%.0fs",
                    epoch + 1,
                    self.epochs,
                    steps,
                    num_steps,
                    pct,
                    total_loss / steps,
                    total_mse / steps,
                    total_cos / steps,
                    total_sim / steps,
                    cur_lr,
                    toks / dt,
                    elapsed,
                    eta,
                )

        denom = max(1, steps)
        return {
            "loss": total_loss / denom,
            "mse": total_mse / denom,
            "cos": total_cos / denom,
            "cos_sim": total_sim / denom,
        }

    @torch.no_grad()
    def _validate(self, epoch: int) -> Dict[str, float]:
        self.student.eval()
        total_loss = 0.0
        total_mse = 0.0
        total_cos = 0.0
        total_sim = 0.0
        steps = 0

        tqdm_fn = get_tqdm()
        pbar = tqdm_fn(
            self.val_loader,
            desc=f"Stage1 Epoch {epoch + 1}/{self.epochs} [Val]",
            leave=False,
        )
        for batch in pbar:
            loss_dict = self._forward_step(batch)
            steps += 1
            total_loss += float(loss_dict["loss"].item())
            total_mse += float(loss_dict["mse"].item())
            total_cos += float(loss_dict["cos"].item())
            total_sim += float(loss_dict["cos_sim"].item())
            pbar.set_postfix(
                val_loss=f"{total_loss / steps:.4f}",
                sim=f"{total_sim / steps:.4f}",
            )

        denom = max(1, steps)
        return {
            "loss": total_loss / denom,
            "mse": total_mse / denom,
            "cos": total_cos / denom,
            "cos_sim": total_sim / denom,
        }

    def fit(self) -> Dict[str, Any]:
        """Run Stage 1 distillation with automatic last.pt resume and best/last checkpointing."""
        start_epoch = 0
        global_step = 0
        best_metric = float("inf")
        history: List[Dict[str, Any]] = []

        trainable_cnt = sum(p.numel() for p in self.student.parameters() if p.requires_grad)
        logger.info(
            "Stage 1 fit start: prefix=%s epochs=%d steps/epoch=%d device=%s amp=%s backend=%s trainable=%d resume=%s",
            self.stage_prefix,
            self.epochs,
            len(self.train_loader),
            self.device,
            self.amp_enabled,
            getattr(self.student, "backend", "N/A"),
            trainable_cnt,
            self.resume_from_last,
        )

        resume_ckpt = self.ckpt_manager.load_last_for_resume(
            self.stage_prefix,
            resume_from_last=self.resume_from_last,
        )
        if resume_ckpt is not None:
            self.student.load_state_dict(resume_ckpt["model_state_dict"])
            if "optimizer_state_dict" in resume_ckpt:
                self.optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in resume_ckpt:
                self.scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in resume_ckpt and self.amp_enabled:
                self.scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            start_epoch = int(resume_ckpt.get("epoch", 0))
            global_step = int(resume_ckpt.get("global_step", 0))
            best_metric = float(resume_ckpt.get("best_metric", best_metric))
            history = list(resume_ckpt.get("history", []))
            if "rng_states" in resume_ckpt:
                restore_rng_states(resume_ckpt["rng_states"])

        if start_epoch >= self.epochs:
            logger.info(
                "Stage 1 (%s) already completed %d/%d epochs; skipping.",
                self.stage_prefix,
                start_epoch,
                self.epochs,
            )
            if history:
                self._write_history(history)
            return {
                "skipped": True,
                "epochs_completed": start_epoch,
                "best_metric": best_metric,
                "history": history,
            }

        for epoch in range(start_epoch, self.epochs):
            train_stats = self._train_epoch(epoch)
            global_step += len(self.train_loader)

            val_stats = self._validate(epoch) if self.val_loader is not None else None
            monitored = float(val_stats["loss"]) if val_stats is not None else float(train_stats["loss"])
            is_best = monitored < best_metric
            if is_best:
                best_metric = monitored

            history.append({"epoch": epoch + 1, "train": train_stats, "val": val_stats})
            state = {
                "stage": self.stage_prefix,
                "epoch": epoch + 1,
                "global_step": global_step,
                "best_metric": best_metric,
                "model_state_dict": self.student.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "scaler_state_dict": self.scaler.state_dict() if self.amp_enabled else {},
                "rng_states": capture_rng_states(),
                "train_stats": train_stats,
                "val_stats": val_stats,
                "history": history,
            }

            self.ckpt_manager.save_checkpoint(
                self.stage_prefix,
                "last.pt",
                state,
                upload=self.upload_checkpoints,
            )
            if is_best:
                self.ckpt_manager.save_checkpoint(
                    self.stage_prefix,
                    "best.pt",
                    {
                        "stage": self.stage_prefix,
                        "epoch": epoch + 1,
                        "best_metric": best_metric,
                        "model_state_dict": self.student.state_dict(),
                        "val_stats": val_stats,
                    },
                    upload=self.upload_checkpoints,
                )
            self._write_history(history)

            logger.info(
                "Stage1 Epoch %d/%d | train_loss=%.4f sim=%.4f | val=%s | best=%.4f",
                epoch + 1,
                self.epochs,
                train_stats["loss"],
                train_stats["cos_sim"],
                f"{val_stats['loss']:.4f}" if val_stats else "N/A",
                best_metric,
            )

        return {
            "skipped": False,
            "epochs_completed": self.epochs,
            "best_metric": best_metric,
            "history": history,
        }


__all__ = [
    "build_cosine_warmup_scheduler",
    "Stage1DistillTrainer",
]
