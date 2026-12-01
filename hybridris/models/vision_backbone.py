"""Pretrained CLIP ResNet-50 multi-scale vision backbone with Stage/BN freeze controls."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def _set_bn_eval(module: nn.Module) -> None:
    """Keep all BatchNorm2d layers in eval mode to preserve pretrained running statistics."""
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()


class CLIPRN50Backbone(nn.Module):
    """
    Extract multi-scale feature maps (C2, C3, C4, C5) from CLIP ModifiedResNet-50.

    Supports both open_clip (act1/act2/act3) and openai/CLIP (relu1/relu2/relu3) stems.
    """

    out_channels: Tuple[int, int, int, int] = (256, 512, 1024, 2048)

    def __init__(
        self,
        visual: Optional[nn.Module] = None,
        model_name: str = "RN50",
        pretrained: str = "openai",
        freeze_stages: int = 3,
        freeze_bn: bool = True,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if visual is None:
            import open_clip

            clip_model, _, _ = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
            )
            visual = clip_model.visual

        self.conv1 = visual.conv1
        self.bn1 = visual.bn1
        self.act1 = getattr(visual, "act1", None) or getattr(visual, "relu1")
        self.conv2 = visual.conv2
        self.bn2 = visual.bn2
        self.act2 = getattr(visual, "act2", None) or getattr(visual, "relu2")
        self.conv3 = visual.conv3
        self.bn3 = visual.bn3
        self.act3 = getattr(visual, "act3", None) or getattr(visual, "relu3")
        self.avgpool = visual.avgpool

        self.layer1 = visual.layer1
        self.layer2 = visual.layer2
        self.layer3 = visual.layer3
        self.layer4 = visual.layer4

        self.freeze_stages = int(freeze_stages)
        self.freeze_bn = bool(freeze_bn)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.apply_freeze_policy(self.freeze_stages, self.freeze_bn)

    def apply_freeze_policy(self, freeze_stages: int = 3, freeze_bn: bool = True) -> None:
        """Freeze stem + stages 1..freeze_stages and optionally lock all BatchNorm layers."""
        self.freeze_stages = int(freeze_stages)
        self.freeze_bn = bool(freeze_bn)

        stem_modules = (self.conv1, self.bn1, self.conv2, self.bn2, self.conv3, self.bn3)
        stage_modules = (self.layer1, self.layer2, self.layer3, self.layer4)

        stem_trainable = self.freeze_stages < 0
        for mod in stem_modules:
            for p in mod.parameters():
                p.requires_grad = stem_trainable

        for idx, stage in enumerate(stage_modules, start=1):
            trainable = idx > self.freeze_stages
            for p in stage.parameters():
                p.requires_grad = trainable

        if self.freeze_bn:
            _set_bn_eval(self)

    def train(self, mode: bool = True) -> "CLIPRN50Backbone":
        super().train(mode)
        if mode:
            if self.freeze_stages >= 0:
                self.bn1.eval()
                self.bn2.eval()
                self.bn3.eval()
            for idx, stage in enumerate(
                (self.layer1, self.layer2, self.layer3, self.layer4), start=1
            ):
                if idx <= self.freeze_stages:
                    stage.eval()
            if self.freeze_bn:
                _set_bn_eval(self)
        return self

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = images
        if x.dtype != self.conv1.weight.dtype:
            x = x.to(dtype=self.conv1.weight.dtype)

        x = self.act1(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        x = self.act3(self.bn3(self.conv3(x)))
        x = self.avgpool(x)

        if self.grad_checkpointing and self.training and torch.is_grad_enabled() and x.requires_grad:
            c2 = checkpoint(self.layer1, x, use_reentrant=False)
            c3 = checkpoint(self.layer2, c2, use_reentrant=False)
            c4 = checkpoint(self.layer3, c3, use_reentrant=False)
            c5 = checkpoint(self.layer4, c4, use_reentrant=False)
        else:
            c2 = self.layer1(x)
            c3 = self.layer2(c2)
            c4 = self.layer3(c3)
            c5 = self.layer4(c4)
        return {"c2": c2, "c3": c3, "c4": c4, "c5": c5}


class DummyVisionBackbone(nn.Module):
    """Lightweight multi-scale pyramid with RN50-compatible stages for CPU unit tests."""

    def __init__(
        self,
        out_channels: Tuple[int, int, int, int] = (32, 64, 128, 256),
        freeze_stages: int = 3,
        freeze_bn: bool = True,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.out_channels = tuple(int(c) for c in out_channels)
        c2, c3, c4, c5 = self.out_channels

        self.stem = nn.Sequential(
            nn.Conv2d(3, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(c4, c5, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c5),
            nn.ReLU(inplace=True),
        )
        self.freeze_stages = int(freeze_stages)
        self.freeze_bn = bool(freeze_bn)
        self.grad_checkpointing = bool(grad_checkpointing)
        self.apply_freeze_policy(self.freeze_stages, self.freeze_bn)

    def apply_freeze_policy(self, freeze_stages: int = 3, freeze_bn: bool = True) -> None:
        self.freeze_stages = int(freeze_stages)
        self.freeze_bn = bool(freeze_bn)
        stem_trainable = self.freeze_stages < 0
        for p in self.stem.parameters():
            p.requires_grad = stem_trainable
        for idx, stage in enumerate(
            (self.layer1, self.layer2, self.layer3, self.layer4), start=1
        ):
            trainable = idx > self.freeze_stages
            for p in stage.parameters():
                p.requires_grad = trainable
        if self.freeze_bn:
            _set_bn_eval(self)

    def train(self, mode: bool = True) -> "DummyVisionBackbone":
        super().train(mode)
        if mode:
            if self.freeze_stages >= 0:
                self.stem.eval()
            for idx, stage in enumerate(
                (self.layer1, self.layer2, self.layer3, self.layer4), start=1
            ):
                if idx <= self.freeze_stages:
                    stage.eval()
            if self.freeze_bn:
                _set_bn_eval(self)
        return self

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(images)
        if self.grad_checkpointing and self.training and torch.is_grad_enabled() and x.requires_grad:
            c2 = checkpoint(self.layer1, x, use_reentrant=False)
            c3 = checkpoint(self.layer2, c2, use_reentrant=False)
            c4 = checkpoint(self.layer3, c3, use_reentrant=False)
            c5 = checkpoint(self.layer4, c4, use_reentrant=False)
        else:
            c2 = self.layer1(x)
            c3 = self.layer2(c2)
            c4 = self.layer3(c3)
            c5 = self.layer4(c4)
        return {"c2": c2, "c3": c3, "c4": c4, "c5": c5}


__all__ = [
    "CLIPRN50Backbone",
    "DummyVisionBackbone",
]
