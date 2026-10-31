"""Решение. Харнесс вызывает apply() один раз до того, как Soup строит модель и тренер.

КАРТА РУЧЕК:
  cross_entropy.py : CHUNK, BLOCK, NUM_WARPS, GRAD_SCALE, COMPUTE_DTYPE (память/скорость CE)
  rms_norm.py      : ROWS_PER_SM, _cfg() (BLOCK/num_warps)
  patch.py         : что и как подменяется; env SOUP_FAST_RMS, SOLUTION_VERBOSE
Дальше: подключить CE вместе с compute_loss; кернелы для остальных 44% поэлементных операций
(не SwiGLU: он пример и не засчитывается).
"""
from .swiglu import patch_qwen2_mlp
from .patch import patch_all, STATS
from .rms_norm import patch_qwen2_rmsnorm
from .cross_entropy import patch_qwen2_loss

def apply():
    patch_qwen2_mlp()   # пример из шаблона: даёт память, но НЕ считается нашим кернелом
    #patch_all()         # наши кернелы
    patch_qwen2_rmsnorm()
    patch_qwen2_loss()


__all__ = ["apply", "STATS"]
