"""Stage 2 End-to-End Referring Image Segmentation Trainer with HF auto-resume."""

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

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
    """Trainer for Stage 2/3 End-to-End RIS supporting HybridRIS and BaselineCRIS."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: Any,
        val_loader: Optional[Any] = None,
        val_loaders: Optional[Dict[str, Any]] = None,
        ckpt_manager: Optional[HFCheckpointManager] = None,
        stage_prefix: str = "stage2",
        stage1_prefix: Optional[str] = "stage1",
        stage1_ckpt_path: Optional[Union[str, Path]] = None,
        init_from_prefix: Optional[str] = None,
        init_from_filename: str = "last.pt",
        init_ckpt_path: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cuda",
        epochs: int = 15,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        vision_early_lr: Optional[float] = None,
        text_lr: Optional[float] = None,
        token_embed_lr: Optional[float] = None,
        weight_decay: float = 0.01,
        warmup_ratio: float = 0.05,
        grad_accum_steps: int = 1,
        lambda_bce: float = 1.0,
        lambda_dice: float = 1.0,
        lambda_con: float = 0.1,
        lambda_inter: float = 0.0,
        lambda_distract: float = 0.0,
        distract_focal_gamma: float = 1.0,
        distract_other_class_weight: float = 0.25,
        lambda_boundary: float = 0.0,
        lambda_intra_con: float = 0.0,
        same_class_margin: float = 0.1,
        temperature: float = 0.07,
        max_grad_norm: float = 1.0,
        eval_threshold: float = 0.5,
        use_amp: bool = True,
        resume_from_last: bool = True,
        upload_checkpoints: bool = True,
        ema_decay: float = 0.0,
        eval_baseline_before_train: bool = False,
        log_interval: Optional[int] = None,
        history_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_loaders = dict(val_loaders) if val_loaders else None
        self.ckpt_manager = ckpt_manager or HFCheckpointManager(enabled=False)
        self.stage_prefix = stage_prefix
        self.stage1_prefix = stage1_prefix
        self.stage1_ckpt_path = Path(stage1_ckpt_path) if stage1_ckpt_path is not None else None
        self.init_from_prefix = init_from_prefix
        self.init_from_filename = str(init_from_filename or "last.pt")
        self.init_ckpt_path = Path(init_ckpt_path) if init_ckpt_path is not None else None

        self.epochs = int(epochs)
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_grad_norm = float(max_grad_norm)
        self.eval_threshold = float(eval_threshold)
        self.amp_enabled = bool(use_amp and self.device.type == "cuda")
        self.resume_from_last = bool(resume_from_last)
        self.upload_checkpoints = bool(upload_checkpoints)
        self.ema_decay = float(ema_decay)
        self.eval_baseline_before_train = bool(eval_baseline_before_train)
        self.log_interval = log_interval
        self.history_path = Path(history_path) if history_path is not None else None
        self._stage_tag = "Stage3" if "stage3" in self.stage_prefix.lower() else "Stage2"
        self.ema_state: Optional[Dict[str, torch.Tensor]] = None

        self.criterion = RISSegmentationLoss(
            lambda_bce=lambda_bce,
            lambda_dice=lambda_dice,
            lambda_con=lambda_con,
            lambda_inter=lambda_inter,
            temperature=temperature,
            lambda_distract=lambda_distract,
            distract_focal_gamma=distract_focal_gamma,
            distract_other_class_weight=distract_other_class_weight,
            lambda_boundary=lambda_boundary,
            lambda_intra_con=lambda_intra_con,
            same_class_margin=same_class_margin,
        )

        pg_kwargs: Dict[str, Any] = {
            "backbone_lr": backbone_lr,
            "head_lr": head_lr,
            "weight_decay": weight_decay,
        }
        if vision_early_lr is not None or text_lr is not None or token_embed_lr is not None:
            pg_kwargs["vision_early_lr"] = vision_early_lr
            pg_kwargs["text_lr"] = text_lr
            pg_kwargs["token_embed_lr"] = token_embed_lr
        param_groups = self.model.get_param_groups(**pg_kwargs)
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

    def _try_load_full_init(self) -> None:
        """Load full model weights from a completed prior stage (e.g., stage2/last.pt) for Stage 3."""
        candidate: Optional[Path] = None
        if self.init_ckpt_path is not None and self.init_ckpt_path.is_file():
            candidate = self.init_ckpt_path
        elif self.init_from_prefix:
            candidate = self.ckpt_manager.download_checkpoint(
                self.init_from_prefix,
                self.init_from_filename,
            )
            if (candidate is None or not candidate.is_file()) and self.init_from_filename != "best.pt":
                candidate = self.ckpt_manager.download_checkpoint(self.init_from_prefix, "best.pt")

        if candidate is None or not candidate.is_file():
            raise FileNotFoundError(
                f"Initial checkpoint not found for {self._stage_tag} "
                f"(init_ckpt_path={self.init_ckpt_path}, init_from_prefix={self.init_from_prefix!r}, "
                f"filename={self.init_from_filename!r})."
            )

        payload = torch.load(str(candidate), map_location="cpu", weights_only=False)
        state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
        self.model.load_state_dict(state, strict=True)
        logger.info("Initialized %s model weights from %s", self._stage_tag, candidate)

    def _init_ema_state(self, loaded_ema: Optional[Dict[str, torch.Tensor]] = None) -> None:
        """Initialize FP32 EMA parameter shadows strictly after initial/resume model loading."""
        if self.ema_decay <= 0.0:
            self.ema_state = None
            return
        self.ema_state = {}
        for name, param in self.model.named_parameters():
            if not param.is_floating_point():
                continue
            if loaded_ema is not None and name in loaded_ema:
                self.ema_state[name] = loaded_ema[name].detach().to(device=self.device, dtype=torch.float32).clone()
            else:
                self.ema_state[name] = param.detach().to(device=self.device, dtype=torch.float32).clone()

    def _update_ema(self) -> None:
        """Update EMA parameter shadows after a successful optimizer step."""
        if self.ema_decay <= 0.0 or self.ema_state is None:
            return
        decay = self.ema_decay
        one_minus = 1.0 - decay
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad and name in self.ema_state:
                    self.ema_state[name].mul_(decay).add_(param.detach().float(), alpha=one_minus)

    def _forward_loss(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        images = batch["images"].to(self.device, non_blocking=True)
        masks = batch["masks"].to(self.device, non_blocking=True)
        q2i = batch["query_to_img_idx"].to(self.device, non_blocking=True)
        ann_ids = batch.get("ann_ids")
        if ann_ids is not None:
            ann_ids = ann_ids.to(self.device, non_blocking=True)
        category_ids = batch.get("category_ids")
        if category_ids is not None:
            category_ids = category_ids.to(self.device, non_blocking=True)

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
                category_ids=category_ids,
                queries_per_image=batch.get("queries_per_image") if self._is_hybrid else None,
            )

    def _evaluate_validation(self, desc_prefix: str) -> Optional[Dict[str, Any]]:
        """Evaluate either multi-split val_loaders or legacy single val_loader."""
        if self.val_loaders:
            per_split: Dict[str, Dict[str, float]] = {}
            metric_keys = ("oIoU", "mIoU", "Pr@0.5", "Pr@0.7", "Pr@0.9")
            for split_name, loader in self.val_loaders.items():
                per_split[split_name] = evaluate_ris_model(
                    model=self.model,
                    dataloader=loader,
                    device=self.device,
                    threshold=self.eval_threshold,
                    use_fp16=self.amp_enabled,
                    desc=f"{desc_prefix} [{split_name}]",
                )
            n_splits = max(1, len(per_split))
            agg: Dict[str, Any] = {
                k: sum(float(v[k]) for v in per_split.values()) / float(n_splits)
                for k in metric_keys
            }
            agg["num_samples"] = sum(int(v["num_samples"]) for v in per_split.values())
            agg["splits"] = per_split
            return agg

        if self.val_loader is not None:
            return evaluate_ris_model(
                model=self.model,
                dataloader=self.val_loader,
                device=self.device,
                threshold=self.eval_threshold,
                use_fp16=self.amp_enabled,
                desc=desc_prefix,
            )
        return None

    def _evaluate_with_ema(
        self,
        desc_prefix: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, torch.Tensor]]]:
        """Compare raw and EMA weights on validation splits, returning winning stats and EMA state if better."""
        raw_val = self._evaluate_validation(desc_prefix)
        if self.ema_decay <= 0.0 or self.ema_state is None or raw_val is None:
            return raw_val, None

        raw_backup = {
            name: param.detach().cpu().clone()
            for name, param in self.model.named_parameters()
            if name in self.ema_state
        }
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self.ema_state:
                    param.copy_(self.ema_state[name].to(device=param.device, dtype=param.dtype))

        try:
            ema_val = self._evaluate_validation(f"{desc_prefix} [EMA]")
            if ema_val is not None and float(ema_val["oIoU"]) >= float(raw_val["oIoU"]):
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                chosen = dict(ema_val)
                chosen["eval_source"] = "ema"
                chosen["raw_oIoU"] = float(raw_val["oIoU"])
                chosen["ema_oIoU"] = float(ema_val["oIoU"])
                return chosen, best_state

            chosen = dict(raw_val)
            chosen["eval_source"] = "raw"
            chosen["raw_oIoU"] = float(raw_val["oIoU"])
            chosen["ema_oIoU"] = float(ema_val["oIoU"]) if ema_val is not None else float(raw_val["oIoU"])
            return chosen, None
        finally:
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if name in raw_backup:
                        param.copy_(raw_backup[name].to(device=param.device, dtype=param.dtype))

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
        total_distract = 0.0
        total_boundary = 0.0
        total_intra_con = 0.0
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
            desc=f"{self._stage_tag} Epoch {epoch + 1}/{self.epochs} [Train]",
        )
        has_extra = (
            self.criterion.lambda_distract > 0.0
            or self.criterion.lambda_boundary > 0.0
            or self.criterion.lambda_intra_con > 0.0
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
                    self._update_ema()
                self.optimizer.zero_grad(set_to_none=True)

            steps += 1
            total_loss += float(loss.item())
            total_bce += float(loss_dict["bce"].item())
            total_dice += float(loss_dict["dice"].item())
            total_con += float(loss_dict["con"].item())
            total_distract += float(loss_dict["distract"].item()) if "distract" in loss_dict else 0.0
            total_boundary += float(loss_dict["boundary"].item()) if "boundary" in loss_dict else 0.0
            total_intra_con += float(loss_dict["intra_con"].item()) if "intra_con" in loss_dict else 0.0

            cur_lr = float(self.optimizer.param_groups[-1]["lr"])
            vram_mb = (
                torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                if self.device.type == "cuda"
                else 0.0
            )
            postfix = {
                "loss": f"{total_loss / steps:.4f}",
                "bce": f"{total_bce / steps:.4f}",
                "dice": f"{total_dice / steps:.4f}",
                "con": f"{total_con / steps:.4f}",
                "lr": f"{cur_lr:.2e}",
                "vram_mb": f"{vram_mb:.0f}",
            }
            if has_extra:
                postfix["dis"] = f"{total_distract / steps:.4f}"
                postfix["bnd"] = f"{total_boundary / steps:.4f}"
            pbar.set_postfix(**postfix)

            if steps == 1 or steps % eff_log_interval == 0 or steps == num_batches:
                elapsed = time.perf_counter() - epoch_t0
                eta = (elapsed / steps) * max(0, num_batches - steps)
                pct = 100.0 * float(steps) / float(num_batches)
                extra_msg = (
                    f" dis={total_distract / steps:.4f} bnd={total_boundary / steps:.4f} ic={total_intra_con / steps:.4f}"
                    if has_extra
                    else ""
                )
                logger.info(
                    "%s Ep %d/%d | step %d/%d (%.1f%%) | loss=%.4f bce=%.4f dice=%.4f con=%.4f%s lr=%.2e vram=%.0fMB | elapsed=%.0fs eta=%.0fs",
                    self._stage_tag,
                    epoch + 1,
                    self.epochs,
                    steps,
                    num_batches,
                    pct,
                    total_loss / steps,
                    total_bce / steps,
                    total_dice / steps,
                    total_con / steps,
                    extra_msg,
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
            "distract": total_distract / denom,
            "boundary": total_boundary / denom,
            "intra_con": total_intra_con / denom,
        }

    def fit(self) -> Dict[str, Any]:
        """Run Stage 2/3 training with automatic last.pt resume and best/last checkpointing."""
        start_epoch = 0
        best_metric = float("-inf")
        history: List[Dict[str, Any]] = []
        loaded_ema: Optional[Dict[str, torch.Tensor]] = None

        trainable_cnt = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(
            "%s fit start: prefix=%s epochs=%d steps/epoch=%d device=%s amp=%s backend=%s trainable=%d resume=%s",
            self._stage_tag,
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
            if isinstance(resume_ckpt.get("ema_state_dict"), dict):
                loaded_ema = resume_ckpt["ema_state_dict"]
            if "rng_states" in resume_ckpt:
                restore_rng_states(resume_ckpt["rng_states"])
        elif self.init_ckpt_path is not None or self.init_from_prefix is not None:
            self._try_load_full_init()
        else:
            self._try_load_stage1_init()

        self._init_ema_state(loaded_ema=loaded_ema)

        if self.eval_baseline_before_train and start_epoch == 0 and (
            self.val_loader is not None or self.val_loaders
        ):
            base_val = self._evaluate_validation(f"{self._stage_tag} Baseline [Val]")
            if base_val is not None:
                best_metric = float(base_val["oIoU"])
                splits_info = ""
                if "splits" in base_val:
                    splits_info = " | " + " ".join(
                        f"{k}={v['oIoU']:.2f}" for k, v in base_val["splits"].items()
                    )
                logger.info(
                    "%s Baseline | val_oIoU=%.2f%s (saved as initial best.pt)",
                    self._stage_tag,
                    best_metric,
                    splits_info,
                )
                self.ckpt_manager.save_checkpoint(
                    self.stage_prefix,
                    "best.pt",
                    {
                        "stage": self.stage_prefix,
                        "epoch": 0,
                        "best_metric": best_metric,
                        "model_state_dict": self.model.state_dict(),
                        "val_stats": base_val,
                    },
                    upload=self.upload_checkpoints,
                )

        if start_epoch >= self.epochs:
            logger.info(
                "%s (%s) already completed %d/%d epochs; skipping.",
                self._stage_tag,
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

            val_stats, ema_best_state = self._evaluate_with_ema(
                f"{self._stage_tag} Epoch {epoch + 1}/{self.epochs} [Val]"
            )
            if val_stats is not None:
                monitored = float(val_stats["oIoU"])
            else:
                monitored = -float(train_stats["loss"])

            is_best = monitored > best_metric
            if is_best:
                best_metric = monitored

            history.append({"epoch": epoch + 1, "train": train_stats, "val": val_stats})
            state: Dict[str, Any] = {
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
            if self.ema_state is not None:
                state["ema_state_dict"] = {k: v.detach().cpu() for k, v in self.ema_state.items()}

            self.ckpt_manager.save_checkpoint(
                self.stage_prefix,
                "last.pt",
                state,
                upload=self.upload_checkpoints,
            )
            if is_best:
                best_weights = ema_best_state if ema_best_state is not None else self.model.state_dict()
                self.ckpt_manager.save_checkpoint(
                    self.stage_prefix,
                    "best.pt",
                    {
                        "stage": self.stage_prefix,
                        "epoch": epoch + 1,
                        "best_metric": best_metric,
                        "model_state_dict": best_weights,
                        "val_stats": val_stats,
                    },
                    upload=self.upload_checkpoints,
                )
            self._write_history(history)

            extra_val = ""
            if val_stats and "splits" in val_stats:
                extra_val = " (" + ", ".join(
                    f"{k}={v['oIoU']:.2f}" for k, v in val_stats["splits"].items()
                ) + ")"
            if val_stats and "eval_source" in val_stats:
                extra_val += f" [{val_stats['eval_source']}]"
            logger.info(
                "%s Epoch %d/%d | train_loss=%.4f | val_oIoU=%s%s | best=%.4f",
                self._stage_tag,
                epoch + 1,
                self.epochs,
                train_stats["loss"],
                f"{val_stats['oIoU']:.2f}" if val_stats else "N/A",
                extra_val,
                best_metric,
            )

        return {
            "skipped": False,
            "epochs_completed": self.epochs,
            "best_metric": best_metric,
            "history": history,
        }


__all__ = ["Stage2SegTrainer"]
