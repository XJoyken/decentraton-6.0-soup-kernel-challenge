"""
Fused Linear + Cross-Entropy  (Стратегия №1: бьём по ПАМЯТИ).

=== ЛИКБЕЗ: в чём проблема базы ===
lm_head (Linear 1536 -> 152064) выдаёт логиты [M, V]. При M ~ 2048 токенов и fp32
это 1.25 ГБ, плюс softmax-копия, плюс градиент того же размера. Это главный
пожиратель пика памяти (14 ГБ против 2.3 ГБ у Unsloth).

=== ЛИКБЕЗ: что делаем ===
Никогда не держим логиты ВСЕХ токенов сразу. Идём чанками по CHUNK строк:
  1) logits_chunk = h_chunk @ W^T             (cuBLAS, быстро, [CHUNK, V])
  2) Triton-кернел: online-softmax по строке -> loss строки И ТУТ ЖЕ, на месте,
     превращает логиты в градиент (softmax - onehot)
  3) grad_h_chunk = grad_logits_chunk @ W      (cuBLAS)
  4) чанк выбрасывается, берём следующий
Градиент по h считается уже в forward (трюк Liger-Kernel), поэтому в backward
ничего пересчитывать не надо: только умножить на grad_out.

=== Почему не нужен grad по W ===
lm_head (он же embed_tokens, tied) заморожен: LoRA стоит только на q_proj/v_proj.
Поэтому градиент по весам словаря НЕ считаем (экономим один огромный GEMM).
Если вдруг W.requires_grad -> patch.py откатится на оригинальный путь.

=== ИСТОЧНИКИ ИДЕЙ (код НЕ копировался, написан с нуля) ===
- Online softmax: Milakov & Gimelshein, "Online normalizer calculation for softmax", 2018.
- Идея "чанковать lm_head + CE и не материализовать логиты", а градиент по hidden
  считать уже в forward: опубликована в Liger-Kernel (FusedLinearCrossEntropy). Здесь
  взята только идея; библиотека не импортируется и не используется.

=== v2: ЧТО ЕЩЁ СЧИТАЕТ КЕРНЕЛ ===
ТЗ требует, чтобы энтропия, точность (TRL) и loss по строкам (rewind.jsonl) совпали с базой
в пределах 3%. База берёт их из полных логитов, которых у нас нет, поэтому кернел считает
по каждой строке ещё и энтропию H = lse - sum(p*x) и top-1 попадание (argmax == метка).
Какие строки подавать и как сдвигать метки - решает вызывающий код (glue), см. patch.py.

=== РУЧКИ (что крутить) ===
CHUNK      строк на чанк. Меньше -> ниже пик памяти, но больше запусков GEMM.
BLOCK      ширина тайла по словарю внутри кернела (степень двойки).
NUM_WARPS  варпов на строку. 8 = хороший старт для V=152k.
GRAD_SCALE защита от underflow в fp16 (см. ниже).
COMPUTE_DTYPE  fp16: на T4 нет bf16, а fp32-GEMM без тензорных ядер в ~8 раз медленнее.
"""
import torch
import triton
import triton.language as tl

IGNORE_INDEX = -100
CHUNK = 256
BLOCK = 4096
NUM_WARPS = 8
# Градиент (p - onehot) хранится в fp16. Мелкие p (< 6e-8) обнулились бы.
# Умножаем на константу ДО записи и делим ПОСЛЕ GEMM (в fp32). Это не меняет математику.
GRAD_SCALE = 256.0
COMPUTE_DTYPE = torch.float16


@triton.jit
def _ce_stats_kernel(
    X_ptr,            # логиты чанка [n, V]; при WRITE_GRAD в конце ЗАМЕНЯЮТСЯ градиентом*GRAD_SCALE
    X_stride,
    Y_ptr,            # метки [n] int64 (IGNORE = строка без loss)
    Loss_ptr,         # loss строки [n] fp32 (0 для IGNORE)
    Ent_ptr,          # энтропия распределения строки [n] fp32 (считается и для IGNORE)
    Hit_ptr,          # 1.0 если argmax == метка (для IGNORE 0.0)
    V,
    IGNORE: tl.constexpr,
    GRAD_SCALE: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    X_ptr += row.to(tl.int64) * X_stride
    y = tl.load(Y_ptr + row)
    valid = y != IGNORE
    y_safe = tl.where(valid, y, 0)
    x_y = tl.load(X_ptr + y_safe).to(tl.float32)

    # Проход 1: online softmax (max m, сумма экспонент d) + индекс максимума.
    m = float("-inf")
    d = 0.0
    best = 0
    for off in range(0, V, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        x = tl.load(X_ptr + cols, mask=cols < V, other=float("-inf")).to(tl.float32)
        blk_max = tl.max(x, 0)
        blk_arg = tl.argmax(x, 0) + off          # первый максимум внутри блока
        best = tl.where(blk_max > m, blk_arg, best)  # строго больше: при ничьей остаётся ранний
        m_new = tl.maximum(m, blk_max)
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), 0)
        m = m_new
    lse = m + tl.log(d)
    tl.store(Loss_ptr + row, tl.where(valid, lse - x_y, 0.0))
    tl.store(Hit_ptr + row, tl.where(valid & (best == y), 1.0, 0.0))

    # Проход 2: энтропия (нужен sum p*x) и, если надо, градиент softmax - onehot на месте логитов.
    scale = tl.where(valid, GRAD_SCALE, 0.0)
    px = 0.0
    for off in range(0, V, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        cmask = cols < V
        x = tl.load(X_ptr + cols, mask=cmask, other=float("-inf")).to(tl.float32)
        p = tl.exp(x - lse)
        px += tl.sum(tl.where(cmask, p * x, 0.0), 0)
        if WRITE_GRAD:
            g = (p - tl.where(cols == y_safe, 1.0, 0.0)) * scale
            tl.store(X_ptr + cols, g.to(X_ptr.dtype.element_ty), mask=cmask)
    tl.store(Ent_ptr + row, lse - px)


class _LinearCE(torch.autograd.Function):
    """h [M, D], weight [V, D], labels [M] -> (sum of row losses, loss_rows, entropy_rows, hit_rows).
    Только первый выход дифференцируем; остальные - статистика для метрик TRL/Soup."""

    @staticmethod
    def forward(ctx, h, weight, labels):
        M, D = h.shape
        V = weight.shape[0]
        need_grad = ctx.needs_input_grad[0]
        hc = h.to(COMPUTE_DTYPE).contiguous()
        # fp32-вес (после prepare_model_for_kbit_training) кастим ОДИН раз за вызов.
        Wc = weight if weight.dtype == COMPUTE_DTYPE else weight.to(COMPUTE_DTYPE)
        dev = h.device
        loss_rows = torch.empty(M, dtype=torch.float32, device=dev)
        ent_rows = torch.empty(M, dtype=torch.float32, device=dev)
        hit_rows = torch.empty(M, dtype=torch.float32, device=dev)
        grad_h = torch.empty(M, D, dtype=COMPUTE_DTYPE, device=dev) if need_grad else None
        for s in range(0, M, CHUNK):
            e = min(s + CHUNK, M)
            logits = hc[s:e] @ Wc.t()
            _ce_stats_kernel[(e - s,)](
                logits, logits.stride(0), labels[s:e], loss_rows[s:e], ent_rows[s:e],
                hit_rows[s:e], V, IGNORE=IGNORE_INDEX, GRAD_SCALE=GRAD_SCALE,
                WRITE_GRAD=need_grad, BLOCK=BLOCK, num_warps=NUM_WARPS)
            if need_grad:
                torch.mm(logits, Wc, out=grad_h[s:e])
        ctx.h_dtype = h.dtype
        if need_grad:
            ctx.save_for_backward(grad_h)
        ctx.mark_non_differentiable(loss_rows, ent_rows, hit_rows)
        return loss_rows.sum(), loss_rows, ent_rows, hit_rows

    @staticmethod
    def backward(ctx, grad_out, *_):
        (grad_h,) = ctx.saved_tensors
        g = grad_h.float() * (grad_out / GRAD_SCALE)   # fp32: grad_out может нести loss-scale
        return g.to(ctx.h_dtype), None, None


def linear_ce(h, weight, labels):
    """Низкоуровневый вход. h [M,D] (строки УЖЕ выбраны и сдвинуты), labels [M] int64.
    Возвращает (loss_sum, loss_rows, entropy_rows, hit_rows)."""
    return _LinearCE.apply(h, weight, labels.contiguous())
