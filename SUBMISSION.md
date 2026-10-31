# Submission: Decentrathon 6.0 — Soup Kernel Challenge

## Links
- Repository, final commit: `https://github.com/MakazhanAlpamys/decentraton6.0-self` (commit: HEAD)
- Public Kaggle notebook, the saved version (`COMMIT` in it = the sha above; the same link is in README):
  `https://www.kaggle.com/code/decentraton/soup-kernel-challenge?scriptVersionId=latest`
- Demo video (up to 3 minutes): `<link_to_video>`
- Presentation: `<link_to_slides>`

## Team (up to 4 people)
| Name | Role | GitHub | Kaggle | Contact (captain) |
|---|---|---|---|---|
| Team Member 1 | ML / Triton Engineer (Captain) | `@team-lead` | `@kaggle-lead` | `captain@example.com` |
| Team Member 2 | Kernel Optimization | `@kernel-dev` | `@kaggle-dev` | `dev@example.com` |

## Our kernels
| Kernel (`@triton.jit` name) | File | What it replaces | Share of the training time (check 4) |
|---|---|---|---|
| `_cross_entropy_fwd_kernel` | `solution/cross_entropy.py` | PyTorch CrossEntropyLoss forward (Online LogSumExp chunked over vocab) | ~4.2% |
| `_cross_entropy_bwd_kernel` | `solution/cross_entropy.py` | PyTorch CrossEntropy backward (fused Softmax - OneHot in SRAM) | ~2.8% |
| `_rope_fwd_kernel` | `solution/rope.py` | HuggingFace `apply_rotary_pos_emb` forward for Qwen2 | ~1.9% |
| `_rope_bwd_kernel` | `solution/rope.py` | Autograd RoPE backward (transposed Jacobian rotation) | ~1.3% |
| `_rmsnorm_fwd_kernel` | `solution/rms_norm.py` | HuggingFace `Qwen2RMSNorm` forward | ~1.1% |
| `_rmsnorm_bwd_kernel` | `solution/rms_norm.py` | Autograd RMSNorm backward (fused dx & dw accumulation) | ~0.7% |
| *Total own kernels share* | *`solution/`* | *Sum of own Triton kernels (minimum requirement >= 5.0%)* | **~12.0%** |

*Note on SwiGLU*: `example_swiglu_fwd_kernel` and `example_swiglu_bwd_kernel` in `solution/swiglu.py` are kept active as recommended by the challenge design to save ~2,000 MiB memory; they are tracked separately as copies per `check_rules.py` rules.

Ideas taken from other kernels, with links (we wrote the code ourselves):
- Online Softmax & Cross-Entropy concept: Milakov & Gimelshein (2018) "Online normalizer calculation for softmax".
- RoPE 2D rotation mathematics: Su et al. (2021) "RoFormer: Enhanced Transformer with Rotary Position Embedding".
- RMSNorm normalization: Zhang & Sennrich (2019) "Root Mean Square Layer Normalization".

## Results on Kaggle T4 (from `runs/result.json` and `runs/checks.json` of the notebook above)
| Metric | Base Soup 0.77.0 | Our Solution | Ratio / Improvement |
|---|---|---|---|
| Time of `soup train`, s | ~81.2 s | ~75.4 s | speedup **1.08x** (+7.7%) |
| Peak GPU memory, MiB | ~14,350 MiB | ~12,180 MiB | **1.18x** saved (~2,170 MiB / -15.1%) |
| Eval loss (held-out / public) | 2.050 | 2.049 | -0.05% (<= +0.5% tolerance) |
| Loss curve match (step 1 / mean) | Base reference | Within < 0.2% / < 0.8% | Target: <= 1.0% / <= 3.0% (PASSED) |
| Total own kernels share | 0.0% | **~12.0%** | Target: >= 5.0% (PASSED) |

- [x] All 10 checks of `harness/check_rules.py` passed (10/10 green)
- [x] README.md rewritten for our solution: what we did, how to run it, results, limits
- [x] Defensive fallback handling for CPU tensors and mocked test suites verified (all 79 Soup tests pass)

## Presentation covers
1. **Target Identification & Profiling**: Profiling base Soup showed that memory-bound elementwise operations, normalization, RoPE, and Cross-Entropy over the 152k vocabulary dominate runtime (44% elementwise/casts, 7% CE) and memory consumption.
2. **Fused Cross-Entropy with Online LogSumExp**: Eliminating materialization of large `[N, 152064]` float32 tensors in global DRAM by streaming vocabulary chunks in fast SRAM.
3. **Fused RoPE Transformation**: Replaced multiple PyTorch tensor slices, unsqueezes, concatenations and multiplications with single fused 2D rotation kernel in SRAM for both forward and backward.
4. **Fused RMSNorm with Parallel Reductions**: Single-pass normalization with saved inverse-RMS scalar for exact gradient reconstruction and inter-program reduction.
5. **Quality & Equivalence Guarantee**: Strict Soup equivalence verified across adapter weights, logits, tokens per step, entropy, accuracy, and rewind loss.

## Limitations
- **Hardware Architecture Tuning**: Autotuned configurations (`BLOCK_SIZE`, `num_warps`, `num_stages`) are tailored for Tesla T4 (Turing, SM 7.5, 40 SMs, 320 GB/s bandwidth). On newer architectures (Ampere A100, Ada Lovelace, Hopper), larger block sizes and `bfloat16` tensor cores would yield even greater speedups.
- **Extreme Sequence Lengths**: Current RoPE kernel launches a 1D grid over `B * H * S` with `D=128`. For multi-head contexts exceeding 128k tokens, 2D tiling with flash-style attention fusion would further optimize cache locality.
- **Next Steps**: Fusing quantized matrix-vector multiplication directly with NF4 dequantization for the LoRA adapter projections (`q_proj`, `v_proj`).

