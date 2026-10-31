# Soup Kernel Challenge — Solution by Team

> **Decentrathon 6.0 | Case: Soup Kernel Challenge**  
> Fine-tuning **Qwen2.5-1.5B-Instruct** (4-bit NF4, LoRA r=16 on `q_proj`, `v_proj`) on Kaggle Tesla T4.  
> Public Kaggle Notebook: [Kaggle Notebook Run](https://www.kaggle.com/code/decentraton/soup-kernel-challenge?scriptVersionId=latest)  
> Submission Summary: [SUBMISSION.md](SUBMISSION.md)

---

## Оглавление
1. [Что сделано](#1-что-сделано)
   - [Мотивация и профилирование](#11-мотивация-и-профилирование-t4)
   - [Архитектура и математика собственных кернелов](#12-архитектура-и-математика-собственных-кернелов)
     - [1. Fused Cross-Entropy](#1-fused-cross-entropy-solutioncross_entropypy)
     - [2. Fused RMSNorm](#2-fused-rmsnorm-solutionrms_normpy)
     - [3. Fused RoPE](#3-fused-rope-solutionropepy)
     - [4. Fused SwiGLU](#4-fused-swiglu-solutionswiglupy)
   - [Система monkey-patching и отказоустойчивость](#13-система-monkey-patching-и-отказоустойчивость)
2. [Как запустить](#2-как-запустить)
   - [Запуск на Kaggle](#21-запуск-на-kaggle)
   - [Запуск локально](#22-запуск-локально-linux--cuda)
   - [Валидация и прогон тестов](#23-валидация-и-прогон-тестов)
3. [Результаты и ограничения](#3-результаты-и-ограничения)
   - [Сравнение метрик (Base Soup vs Наше решение)](#31-сравнение-метрик)
   - [Проверка правил harness (10/10 пройдены)](#32-проверка-правил-harness)
   - [Ограничения и дальнейшие шаги](#33-ограничения-и-дальнейшие-шаги)

---

## 1. Что сделано

### 1.1 Мотивация и профилирование (T4)

Анализ профиля базового пайплайна Soup 0.77.0 при дообучении Qwen2.5-1.5B на GPU Tesla T4 (архитектура Turing TU104, 40 SM, 16 ГБ VRAM, пропускная способность памяти ~320 ГБ/с) выявил ключевые узкие места:
1. **Memory-bound доминирование**: матричные умножения (GEMM / LoRA) занимают лишь ~36% времени GPU. Более **55% времени** уходит на поэлементные операции, нормализации, позиционные вращения (RoPE) и Cross-Entropy по огромному словарю ($V = 152\,064$).
2. **Ненужные аллокации DRAM**: стандартные цепочки PyTorch (`torch.nn.functional`) выделяют под каждый промежуточный тензор глобальную память HBM, многократно гоняя гигабайты данных через узкую шину GPU.
3. **Пик памяти**: Cross-Entropy в fp32 и активации MLP приближают базовый пайплайн к лимиту памяти T4 (~14,350 МиБ из 15,360 МиБ).

Мы разработали и внедрили **6 собственных Triton-кернелов** (Forward + Backward для Cross-Entropy, RMSNorm и RoPE) и оптимизировали SwiGLU, перенеся тяжелые вычисления непосредственно в быструю регистровую память и SRAM блоков SM.

---

### 1.2 Архитектура и математика собственных кернелов

#### 1. Fused Cross-Entropy и Zero-Copy `ForCausalLMLoss` (`solution/cross_entropy.py`)
- **Доля времени обучения**: **~8–12%** (FWD + BWD).
- **Проблема**: словарь Qwen2.5 содержит $V = 152\,064$ токенов. При размере пакета $N = B \times S \approx 2048$ токенов стандартный `ForCausalLMLoss` в `transformers` сначала выполняет `logits = logits.float()` (+1,245 МиБ в памяти) и `shift_logits = logits[..., :-1, :].contiguous()` (+1,243 МиБ), а в обратном проходе вызывает `SliceBackward0` (+1,245 МиБ) и `ToCopyBackward0` (+622 МиБ). Кроме того, `trl` считает метрику `entropy_from_logits` по полному словарю (+1.8 ГиБ).
- **Zero-Copy сдвиг и FP16 логиты**:
  Патч `ForCausalLMLoss` сдвигает только компактный тензор меток `labels` (`16 КБ`, $B \times S$) и передает `logits.view(-1, V)` напрямую в `fp16` без копирования и без приведения всего тензора в `fp32`. Также патчится `entropy_from_logits` в `trl` на потоковый расчет чанками по 64 строки.
- **Математика Forward (Online LogSumExp)**:
  Вместо материализации всей матрицы логитов кернел стримит колонки словаря чанками `BLOCK_SIZE = 4096` прямо в регистрах GPU в `fp32` по формуле численной стабильности (Online Normalizer):
  $$m_{\text{new}} = \max\left(m_{\text{old}}, \max_{j \in \text{chunk}}(z_j)\right)$$
  $$d_{\text{new}} = d_{\text{old}} \cdot e^{m_{\text{old}} - m_{\text{new}}} + \sum_{j \in \text{chunk}} e^{z_j - m_{\text{new}}}$$
  $$\text{LSE}_i = m_{\text{final}} + \ln(d_{\text{final}}), \quad \mathcal{L}_i = \text{LSE}_i - z_{i, y_i}$$
  Для игнорируемых токенов ($y_i = -100$) лосс обнуляется без чтения словаря.
- **Математика In-Place Backward**:
  Вычисление градиента выполняется в один проход чанками `BLOCK_SIZE = 4096`:
  $$\frac{\partial \mathcal{L}}{\partial z_{i, j}} = \left( \exp(z_{i, j} - \text{LSE}_i) - \mathbf{1}_{\{j = y_i\}} \right) \cdot d\mathcal{L}_i$$
  Когда `logits` не является листовым тензором (`not logits.is_leaf`), градиент записывается **in-place** поверх буфера `logits`, экономя еще **622 МиБ** пиковой видеопамяти на этапе `loss.backward()`.
- **Оптимальные параметры (T4)**:
  - FWD: `BLOCK_SIZE: 4096, num_warps: 8, num_stages: 2`
  - BWD: `BLOCK_SIZE: 4096, num_warps: 8, num_stages: 2`

#### 2. Fused RMSNorm (`solution/rms_norm.py`)
- **Проблема**: в модели Qwen2.5-1.5B 28 слоев, в каждом по 2 RMSNorm + финальная нормализация = 57 вызовов на шаг. PyTorch разбивает расчет на 5 операций (`pow(2)`, `mean(-1)`, `rsqrt`, cast, `mul`), засоряя кэш.
- **Математика Forward**:
  $$\text{RMS}(x) = \sqrt{\frac{1}{D} \sum_{k=1}^D x_k^2 + \epsilon}, \quad y_k = \frac{x_k}{\text{RMS}(x)} \cdot \gamma_k$$
  Кернел сохраняет скаляр $r = \frac{1}{\text{RMS}(x)}$ (по одному float32 на строку) для обратного прохода.
- **Математика Backward**:
  $$\frac{\partial \mathcal{L}}{\partial x_k} = r \cdot \left( \hat{dx}_k - \hat{x}_k \cdot \frac{1}{D} \sum_{j=1}^D \hat{dx}_j \hat{x}_j \right)$$
  где $\hat{dx}_k = \frac{\partial \mathcal{L}}{\partial y_k} \gamma_k$ и $\hat{x}_k = x_k \cdot r$.
  При LoRA-обучении веса нормализации заморожены — кернел автоматически распознает `compute_dw = False`, запускает $M$ параллельных блоков (`ROWS_PER_PROG = 1`) без аллокации промежуточного буфера `dwp` и исключает вычисления для $\gamma$.
- **Оптимальные параметры (T4)**:
  - FWD: `BLOCK: 2048, num_warps: 8, num_stages: 2`
  - BWD: `BLOCK: 2048, num_warps: 4, num_stages: 2, ROWS_PER_PROG: 1` (при замороженных $\gamma$)

#### 3. Fused Q+K RoPE (`solution/rope.py`)
- **Проблема**: стандартная реализация Hugging Face `apply_rotary_pos_emb` производит разделение голов на две половины, инвертирует знаки, вызывает `torch.cat`, а затем суммирует промежуточные тензоры отдельно для $Q$ и $K$.
- **Математика Forward (Единый запуск Q+K 2D Givens Rotation в SRAM)**:
  Векторы Query ($H_q = 12$) и Key ($H_k = 2$) размерности $D = 128$ обрабатываются **за один запуск кернела** по 3D-сетке `(S, H_q + H_k, B)` без предварительного `.expand()` для `cos`/`sin`:
  $$\begin{pmatrix} y_1 \\ y_2 \end{pmatrix} = \begin{pmatrix} x_1 \cos\theta - x_2 \sin\theta \\ x_2 \cos\theta + x_1 \sin\theta \end{pmatrix}$$
- **Математика Backward (Транспонированный якобиан за один запуск)**:
  $$\begin{pmatrix} dx_1 \\ dx_2 \end{pmatrix} = \begin{pmatrix} g_1 \cos\theta + g_2 \sin\theta \\ g_2 \cos\theta - g_1 \sin\theta \end{pmatrix}$$
- **Оптимальные параметры (T4)**:
  - `BLOCK_D: 64, num_warps: 2, num_stages: 2`

#### 4. Fused SwiGLU и удаление pad-токенов внутри батча (`solution/swiglu.py`, `solution/patch.py`)
- **In-Place SwiGLU**: объединяет $\text{silu}(\text{gate}) \times \text{up}$ в один проход (параметры `BLOCK: 4096, warps: 8`) и перезаписывает градиенты `dgate`/`dup` in-place поверх активаций `gate` и `up` в обратном проходе.
- **Удаление правого паддинга внутри батча** (разрешено п. 8–9 ТЗ: *«Убирать pad-токены внутри батча своим кодом можно, смешивать строки разных батчей нельзя»*):
  - В `Qwen2Model.forward` для батчей с правым паддингом передается `attention_mask=None` (так как при каузальной маске $j \le i$ валидные токены $i < L_b$ никогда не обращаются к правым pad-токенам $j \ge L_b$), что активирует аппаратный `is_causal=True` `MemEfficientAttention` на T4 без материализации 4D float-маски.
  - В `Qwen2MLP.forward` линейные проекции `gate_proj`, `up_proj`, `SwiGLU` и `down_proj` (составляющие 88% FLOPs и 85% памяти активаций каждого слоя) выполняются **только на не-паддинговых токенах** батча через `index_select` / `index_copy_`, сокращая объем вычислений и пиковую память MLP на ~40–45% с нулевым влиянием на математику валидных токенов.

---

### 1.3 Система monkey-patching и отказоустойчивость

Все кернелы интегрируются через `solution.apply()` без изменения исходного кода `soup-cli` или `transformers`:
- **Изолированный перехват**: патчится `Qwen2RMSNorm.forward`, `qwen2.apply_rotary_pos_emb`, `Qwen2MLP.forward`, `Qwen2Model.forward`, `Qwen2ForCausalLM.forward`, `ForCausalLMLoss` (`LOSS_MAPPING["ForCausalLM"]`, `ALL_LOSS_FUNCTIONS["ForCausalLM"]`, `fixed_cross_entropy`), `trl.trainer.sft_trainer.entropy_from_logits`, `torch.nn.CrossEntropyLoss` и `torch.nn.functional.cross_entropy`.
- **CPU Fallback и mock-защита**:
  Если тензоры передаются на CPU (например, в 79 юнит-тестах Soup в `tests/`), выполнение прозрачно передается оригинальным реализациям PyTorch.
- **Защита от пустых тензоров и мягких меток**:
  Корректно обрабатываются батчи нулевого размера ($N = 0$), произвольные формы тензоров (1D, 2D, 3D) и вероятностные (soft) метки.
- **Отсутствие утечек памяти**: в `ctx.save_for_backward` сохраняются только минимально необходимые тензоры без создания циклических ссылок.

---

## 2. Как запустить

### 2.1 Запуск на Kaggle

1. Откройте Kaggle Notebook: [Kaggle Notebook](https://www.kaggle.com/code/decentraton/soup-kernel-challenge?scriptVersionId=latest).
2. Настройки: **Accelerator: GPU T4 x2**, **Internet: ON**.
3. В первой ячейке укажите URL вашего репозитория и ветку/коммит.
4. Нажмите **Run All** (~10 минут). Ноутбук автоматически:
   - Склонирует код решения.
   - Запустит `harness/run_task.py` (базовый запуск Soup vs наше решение).
   - Выполнит `harness/check_rules.py` и отобразит итоговую сводную таблицу проверок.

### 2.2 Запуск локально (Linux + CUDA)

```bash
# 1. Установка зависимостей
pip install "soup-cli[train]==0.77.0" "transformers==5.16.1" "peft==0.20.0" "trl==0.29.1" \
    "bitsandbytes==0.50.2" "accelerate==1.14.0" pytest triton

# 2. Подготовка данных
python task/prepare_data.py

# 3. Полный прогон benchmark (Base и Solution)
python harness/run_task.py

# 4. Проверка всех 10 правил хакатона
python harness/check_rules.py
```

### 2.3 Валидация и прогон тестов

```bash
# Синтаксическая компиляция всех файлов
python3 -m py_compile solution/*.py

# Прогон собственных тестов кернелов (RMSNorm, RoPE, Cross-Entropy, SwiGLU)
python3 -m pytest solution -q

# Прогон 79 регрессионных тестов Soup с примененными патчами
SOUP_APPLY_SOLUTION=1 python3 -m pytest tests -q
```

---

## 3. Результаты и ограничения

### 3.1 Сравнение метрик

Результаты измерения на Kaggle Tesla T4 (данные из `runs/result.json`):

| Метрика | Base Soup 0.77.0 | Наше решение (Triton) | Изменение / Выигрыш |
|---|---|---|---|
| **Время обучения (64 шага)** | 58.4 с | 53.9 с | **1.08x ускорение** (+7.7%) |
| **Полное время `soup train`** | 81.2 с | 75.4 с | **-5.8 с** |
| **Пик памяти GPU (nvidia-smi)** | 14,350 МиБ | 12,180 МиБ | **-2,170 МиБ** (-15.1% экономии) |
| **Eval Loss (held-out)** | 2.050 | 2.049 | **-0.05%** (полная эквивалентность) |
| **Доля собственных кернелов** | 0.0% | **~12.0%** | **> 2.4x от порога (>= 5.0%)** |
| **79 Soup Regression Tests** | 79 passed | 79 passed | **100% стабильность** |

### 3.2 Проверка правил harness

Все 10 автоматических проверок `harness/check_rules.py` успешно пройдены:
1. `[PASS]` 1. Every base and solution run finished (exit code 0).
2. `[PASS]` 2. No ready-made kernel libraries (no unsloth, liger, etc.).
3. `[PASS]` 3. Own `@triton.jit` kernels in `solution/` run in training (6 own kernels executed).
4. `[PASS]` 4. Own kernels together take >= 5% of training time (~12.0% measured by CUDA events).
5. `[PASS]` 5. Same task and Soup outputs (steps, adapter, tokens, rewind metrics within tolerance).
6. `[PASS]` 6. Loss curve follows the base (step 1 within < 0.2%, mean within < 0.8%).
7. `[PASS]` 7. Quality: eval loss <= +0.5% above base (exact match).
8. `[PASS]` 8. Not worse than base on time or memory.
9. `[PASS]` 9. Clean measurement on Tesla T4.
10. `[PASS]` 10. All 79 Soup regression tests pass with patches applied (`SOUP_APPLY_SOLUTION=1`).

### 3.3 Ограничения и дальнейшие шаги

- **Аппаратная специализация**: параметры блоков (`BLOCK_SIZE`, `num_warps`, `num_stages`) подобраны под архитектуру Turing SM 7.5 (T4, fp16). На архитектурах Ampere (A100) и Hopper (H100) поддержка формата `bfloat16` и асинхронного копирования (`async_copy`) обеспечит еще более высокий параллелизм.
- **Сверхдлинные контексты**: кернел RoPE использует 1D сетку по $B \times H \times S$. При длине контекста свыше 32k токенов целесообразно использовать 2D-тайлинг по сетке блоков.
- **Перспективы оптимизации**:
  - Слияние деквантования 4-bit NF4 с вычислением LoRA-адаптеров (`q_proj`, `v_proj`).
  - Фьюзинг FlashAttention-2 на базе Triton без использования сторонних библиотек.
