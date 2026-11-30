"""Stage 2 End-to-End Referring Image Segmentation Trainer with HF auto-resume."""

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

from hybridris.engine.evaluator import evaluate_ris_model
from hybridris.engine.hf_checkpoint import HFCheckpointManager
from hybridris.engine.trainer_distill import _make_grad_scaler, build_cosine_warmup_scheduler
from hybridris.losses.seg_loss import RISSegmentationLoss
from hybridris.utils.logging import get_logger, get_tqdm
from hybridris.utils.seed import capture_rng_states, restore_rng_states

logger = get_logger(__name__)


class Stage2SegTrainer:
    """Trainer for Stage 2 End-to-End RIS supporting HybridRIS and BaselineCRIS."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: Any,
        val_loader: Optional[Any] = None,
        ckpt_manager: Optional[HFCheckpointManager] = None,
        stage_prefix: str = "stage2",
        stage1_prefix: Optional[str] = "stage1",
        stage1_ckpt_path: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cuda",
        epochs: int = 15,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.05,
        grad_accum_steps: int = 1,
        lambda_bce: float = 1.0,
        lambda_dice: float = 1.0,
        lambda_con: float = 0.1,
        lambda_inter: float = 0.0,
        temperature: float = 0.07,
        max_grad_norm: float = 1.0,
        eval_threshold: float = 0.5,
        use_amp: bool = True,
        resume_from_last: bool = True,
        upload_checkpoints: bool = True,
        log_interval: Optional[int] = None,
        history_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.ckpt_manager = ckpt_manager or HFCheckpointManager(enabled=False)
        self.stage_prefix = stage_prefix
        self.stage1_prefix = stage1_prefix
        self.stage1_ckpt_path = Path(stage1_ckpt_path) if stage1_ckpt_path is not None else None

        self.epochs = int(epochs)
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_grad_norm = float(max_grad_norm)
        self.eval_threshold = float(eval_threshold)
        self.amp_enabled = bool(use_amp and self.device.type == "cuda")
        self.resume_from_last = bool(resume_from_last)
        self.upload_checkpoints = bool(upload_checkpoints)
        self.log_interval = log_interval
        self.history_path = Path(history_path) if history_path is not None else None

        self.criterion = RISSegmentationLoss(
            lambda_bce=lambda_bce,
            lambda_dice=lambda_dice,
            lambda_con=lambda_con,
            lambda_inter=lambda_inter,
            temperature=temperature,
        )

        param_groups = self.model.get_param_groups(
            backbone_lr=backbone_lr,
            head_lr=head_lr,
            weight_decay=weight_decay,
        )
        self.optimizer = torch.optim.AdamW(param_groups)

        steps_per_epoch = max(1, math.ceil(len(self.train_loader) / float(self.grad_accum_steps)))
        total_steps = max(1, steps_per_epoch * self.epochs)
        warmup_steps = int(total_steps * float(warmup_ratio))
        self.scheduler = build_cosine_warmup_scheduler(self.optimizer, total_steps, warmup_steps)
        self.scaler = _make_grad_scaler(enabled=self.amp_enabled)
        self._is_hybrid = hasattr(self.model, "set_backend")

    def _try_load_stage1_init(self) -> None:
        """Initialize HybridVarlenTextEncoder from Stage 1 best.pt when starting Stage 2 fresh."""
        if not hasattr(self.model, "load_distilled_text_encoder"):
            return

        candidate: Optional[Path] = None
        if self.stage1_ckpt_path is not None and self.stage1_ckpt_path.is_file():
            candidate = self.stage1_ckpt_path
        elif self.stage1_prefix:
            candidate = self.ckpt_manager.download_checkpoint(self.stage1_prefix, "best.pt")

        if candidate is None or not candidate.is_file():
            logger.info("No Stage 1 best.pt found; training Stage 2 text encoder from current weights.")
            return

        try:
            self.model.load_distilled_text_encoder(candidate, strict=True)
            logger.info("Initialized HybridVarlenTextEncoder from Stage 1 checkpoint: %s", candidate)
        except Exception as exc:
            logger.warning("Could not load Stage 1 weights from %s: %s", candidate, exc)

    def _forward_loss(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        images = batch["images"].to(self.device, non_blocking=True)
        masks = batch["masks"].to(self.device, non_blocking=True)
        q2i = batch["query_to_img_idx"].to(self.device, non_blocking=True)
        ann_ids = batch.get("ann_ids")
        if ann_ids is not None:
            ann_ids = ann_ids.to(self.device, non_blocking=True)

        with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp_enabled):
            if self._is_hybrid:
                out = self.model(
                    images=images,
                    input_ids_packed=batch.get("input_ids_packed").to(self.device, non_blocking=True)
                    if batch.get("input_ids_packed") is not None
                    else None,
                    cu_seqlens_self=batch.get("cu_seqlens_self").to(self.device, non_blocking=True)
                    if batch.get("cu_seqlens_self") is not None
                    else None,
                    cu_seqlens_q_cross=batch.get("cu_seqlens_q_cross").to(self.device, non_blocking=True)
                    if batch.get("cu_seqlens_q_cross") is not None
                    else None,
                    query_to_img_idx=q2i,
                    max_seqlen_self=batch.get("max_seqlen_self"),
                    max_seqlen_q_cross=batch.get("max_seqlen_q_cross"),
                    input_ids_padded=batch.get("input_ids_padded").to(self.device, non_blocking=True)
                    if batch.get("input_ids_padded") is not None
                    else None,
                    padding_mask=batch.get("padding_mask").to(self.device, non_blocking=True)
                    if batch.get("padding_mask") is not None
                    else None,
                    queries_per_image=batch.get("queries_per_image"),
                )
            else:
                out = self.model(
                    images=images,
                    input_ids_clip77=batch["input_ids_clip77"].to(self.device, non_blocking=True),
                    query_to_img_idx=q2i,
                )

            return self.criterion(
                mask_logits=out["mask_logits"],
                masks=masks,
                vis_con_feat=out.get("vis_con_feat"),
                text_con_feat=out.get("text_con_feat"),
                query_to_img_idx=out.get("query_to_img_idx", q2i),
                ann_ids=ann_ids,
                queries_per_image=batch.get("queries_per_image") if self._is_hybrid else None,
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
        self.model.train()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        total_loss = 0.0
        total_bce = 0.0
        total_dice = 0.0
        total_con = 0.0
        steps = 0
        num_batches = max(1, len(self.train_loader))
        eff_log_interval = (
            max(1, num_batches // 10) if self.log_interval is None else max(1, int(self.log_interval))
        )
        epoch_t0 = time.perf_counter()
        trainable = [p for p in self.model.parameters() if p.requires_grad]

        self.optimizer.zero_grad(set_to_none=True)
        tqdm_fn = get_tqdm()
        pbar = tqdm_fn(
            self.train_loader,
            desc=f"Stage2 Epoch {epoch + 1}/{self.epochs} [Train]",
        )
        for batch_idx, batch in enumerate(pbar):
            loss_dict = self._forward_loss(batch)
            loss = loss_dict["loss"]
            loss_scaled = loss / float(self.grad_accum_steps)
            self.scaler.scale(loss_scaled).backward()

            should_step = ((batch_idx + 1) % self.grad_accum_steps == 0) or (
                batch_idx + 1 == num_batches
            )
            if should_step:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, self.max_grad_norm)
                scale_before = self.scaler.get_scale() if self.amp_enabled else None
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if scale_before is None or self.scaler.get_scale() >= scale_before:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

            steps += 1
            total_loss += float(loss.item())
            total_bce += float(loss_dict["bce"].item())
            total_dice += float(loss_dict["dice"].item())
            total_con += float(loss_dict["con"].item())

            cur_lr = float(self.optimizer.param_groups[-1]["lr"])
            vram_mb = (
                torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                if self.device.type == "cuda"
                else 0.0
            )
            pbar.set_postfix(
                loss=f"{total_loss / steps:.4f}",
                bce=f"{total_bce / steps:.4f}",
                dice=f"{total_dice / steps:.4f}",
                con=f"{total_con / steps:.4f}",
                lr=f"{cur_lr:.2e}",
                vram_mb=f"{vram_mb:.0f}",
            )

            if steps == 1 or steps % eff_log_interval == 0 or steps == num_batches:
                elapsed = time.perf_counter() - epoch_t0
                eta = (elapsed / steps) * max(0, num_batches - steps)
                pct = 100.0 * float(steps) / float(num_batches)
                logger.info(
                    "Stage2 Ep %d/%d | step %d/%d (%.1f%%) | loss=%.4f bce=%.4f dice=%.4f con=%.4f lr=%.2e vram=%.0fMB | elapsed=%.0fs eta=%.0fs",
                    epoch + 1,
                    self.epochs,
                    steps,
                    num_batches,
                    pct,
                    total_loss / steps,
                    total_bce / steps,
                    total_dice / steps,
                    total_con / steps,
                    cur_lr,
                    vram_mb,
                    elapsed,
                    eta,
                )

        denom = max(1, steps)
        return {
            "loss": total_loss / denom,
            "bce": total_bce / denom,
            "dice": total_dice / denom,
            "con": total_con / denom,
        }

    def fit(self) -> Dict[str, Any]:
        """Run Stage 2 training with automatic last.pt resume and best/last checkpointing."""
        start_epoch = 0
        best_metric = float("-inf")
        history: List[Dict[str, Any]] = []

        trainable_cnt = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(
            "Stage 2 fit start: prefix=%s epochs=%d steps/epoch=%d device=%s amp=%s backend=%s trainable=%d resume=%s",
            self.stage_prefix,
            self.epochs,
            len(self.train_loader),
            self.device,
            self.amp_enabled,
            getattr(self.model, "backend", "N/A"),
            trainable_cnt,
            self.resume_from_last,
        )

        resume_ckpt = self.ckpt_manager.load_last_for_resume(
            self.stage_prefix,
            resume_from_last=self.resume_from_last,
        )
        if resume_ckpt is not None:
            self.model.load_state_dict(resume_ckpt["model_state_dict"])
            if "optimizer_state_dict" in resume_ckpt:
                self.optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in resume_ckpt:
                self.scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in resume_ckpt and self.amp_enabled:
                self.scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            start_epoch = int(resume_ckpt.get("epoch", 0))
            best_metric = float(resume_ckpt.get("best_metric", best_metric))
            history = list(resume_ckpt.get("history", []))
            if "rng_states" in resume_ckpt:
                restore_rng_states(resume_ckpt["rng_states"])
        else:
            self._try_load_stage1_init()

        if start_epoch >= self.epochs:
            logger.info(
                "Stage 2 (%s) already completed %d/%d epochs; skipping.",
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

            val_stats = None
            if self.val_loader is not None:
                val_stats = evaluate_ris_model(
                    model=self.model,
                    dataloader=self.val_loader,
                    device=self.device,
                    threshold=self.eval_threshold,
                    use_fp16=self.amp_enabled,
                    desc=f"Stage2 Epoch {epoch + 1}/{self.epochs} [Val]",
                )
                monitored = float(val_stats["oIoU"])
            else:
                monitored = -float(train_stats["loss"])

            is_best = monitored > best_metric
            if is_best:
                best_metric = monitored

            history.append({"epoch": epoch + 1, "train": train_stats, "val": val_stats})
            state = {
                "stage": self.stage_prefix,
                "epoch": epoch + 1,
                "best_metric": best_metric,
                "model_state_dict": self.model.state_dict(),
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
                        "model_state_dict": self.model.state_dict(),
                        "val_stats": val_stats,
                    },
                    upload=self.upload_checkpoints,
                )
            self._write_history(history)

            logger.info(
                "Stage2 Epoch %d/%d | train_loss=%.4f | val_oIoU=%s | best=%.4f",
                epoch + 1,
                self.epochs,
                train_stats["loss"],
                f"{val_stats['oIoU']:.2f}" if val_stats else "N/A",
                best_metric,
            )

        return {
            "skipped": False,
            "epochs_completed": self.epochs,
            "best_metric": best_metric,
            "history": history,
        }


__all__ = ["Stage2SegTrainer"]
