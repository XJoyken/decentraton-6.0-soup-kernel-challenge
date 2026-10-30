"""
Monkey-patching: подменяем поведение Qwen2 в памяти, Soup не трогаем.

ЭТАП 1 (сейчас включён): только Triton RMSNorm - он НЕ меняет ни один выход Soup/TRL.
ЭТАП 2 (ещё не включён): Fused Linear+CE. Он убирает логиты, а TRL по ним считает
entropy/mean_token_accuracy, Soup пишет loss строк в rewind.jsonl (проверка №5, допуск 3%).
Поэтому CE подключается только вместе с подменой compute_loss, которая отдаёт эти метрики
из кернела (cross_entropy.linear_ce). Для этого нужны исходники TRL compute_loss и
RewindSFTTrainer (см. переписку), пока CE-патча тут нет специально.

=== ЛИКБЕЗ: патчим МЕТОД класса, а не переменную класса ===
`qwen2.Qwen2RMSNorm = Fast...` сработает, только если сделать ДО создания модели.
`Qwen2RMSNorm.forward = ...` работает всегда: и для готовых слоёв, и для будущих.

ENV: SOUP_FAST_RMS=0 выключает RMSNorm-патч (A/B). SOLUTION_VERBOSE=1 - логи.
"""
import os

_APPLIED = False
STATS = {"rms_fast": 0, "rms_fallback": 0}


def _log(msg):
    if os.environ.get("SOLUTION_VERBOSE", "1") == "1":
        print(f"[solution] {msg}", flush=True)


def _patch_rmsnorm():
    import transformers.models.qwen2.modeling_qwen2 as qwen2
    from .rms_norm import FastRMSNormFn

    orig = qwen2.Qwen2RMSNorm.forward

    def fast_forward(self, hidden_states):
        if not hidden_states.is_cuda:           # тесты Soup с фейками / CPU: оригинал
            STATS["rms_fallback"] += 1
            return orig(self, hidden_states)
        eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6))
        STATS["rms_fast"] += 1
        return FastRMSNormFn.apply(hidden_states, self.weight, eps)

    qwen2.Qwen2RMSNorm.forward = fast_forward
    _log("Qwen2RMSNorm.forward -> Triton")


def patch_all():
    global _APPLIED
    if _APPLIED:
        return
    if os.environ.get("SOUP_FAST_RMS", "1") == "1":
        _patch_rmsnorm()
    _APPLIED = True
