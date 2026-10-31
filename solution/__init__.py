"""Решение для Soup Kernel Challenge (Decentrathon 6.0).
Харнесс вызывает apply() один раз до того, как Soup строит модель и тренер.
"""
from .patch import patch_all, patch_qwen2_model, STATS
from .swiglu import patch_qwen2_mlp
from .rms_norm import patch_qwen2_rmsnorm
from .rope import patch_qwen2_rope
from .cross_entropy import patch_qwen2_loss


def apply():
    patch_all()


__all__ = [
    "apply",
    "STATS",
    "patch_all",
    "patch_qwen2_model",
    "patch_qwen2_mlp",
    "patch_qwen2_rmsnorm",
    "patch_qwen2_rope",
    "patch_qwen2_loss",
]

