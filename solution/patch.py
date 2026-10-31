"""
Monkey-patching: подменяем поведение Qwen2 в памяти GPU, Soup не трогаем.

1. SwiGLU: solution/swiglu.py (пример из шаблона, уменьшает память)
2. RMSNorm: solution/rms_norm.py (Triton forward + backward)
3. RoPE: solution/rope.py (Triton forward + backward)
4. Cross-Entropy: solution/cross_entropy.py (Triton forward + backward)
"""
import os

_APPLIED = False
STATS = {
    "rms_fast": 0, "rms_fallback": 0,
    "rope_fast": 0, "rope_fallback": 0,
    "ce_fast": 0, "ce_fallback": 0,
}


def _log(msg):
    if os.environ.get("SOLUTION_VERBOSE", "1") == "1":
        print(f"[solution] {msg}", flush=True)


def patch_all():
    global _APPLIED
    if _APPLIED:
        return

    # 1. SwiGLU (пример из шаблона)
    try:
        from .swiglu import patch_qwen2_mlp
        patch_qwen2_mlp()
        _log("Qwen2MLP.forward -> Triton SwiGLU")
    except Exception as exc:
        _log(f"Warning: SwiGLU patch failed: {exc}")

    # 2. RMSNorm (наш собственный кернел)
    try:
        from .rms_norm import patch_qwen2_rmsnorm
        patch_qwen2_rmsnorm()
        _log("Qwen2RMSNorm.forward -> Triton RMSNorm")
    except Exception as exc:
        _log(f"Warning: RMSNorm patch failed: {exc}")

    # 3. RoPE (наш собственный кернел)
    try:
        from .rope import patch_qwen2_rope
        patch_qwen2_rope()
        _log("qwen2.apply_rotary_pos_emb -> Triton RoPE")
    except Exception as exc:
        _log(f"Warning: RoPE patch failed: {exc}")

    # 4. Cross-Entropy (наш собственный кернел)
    try:
        from .cross_entropy import patch_qwen2_loss
        patch_qwen2_loss()
        _log("CrossEntropy / fixed_cross_entropy -> Triton Cross-Entropy")
    except Exception as exc:
        _log(f"Warning: Cross-Entropy patch failed: {exc}")

    _APPLIED = True
