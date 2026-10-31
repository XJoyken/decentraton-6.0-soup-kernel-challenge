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


def patch_qwen2_model():
    """Hook Qwen2Model.forward to prune right-padding tokens inside a batch during training."""
    try:
        import torch
        import torch.nn.functional as F
        from transformers.models.qwen2 import modeling_qwen2
        from .swiglu import set_current_valid_indices, clear_current_valid_indices
    except Exception:
        return

    orig_model_forward = getattr(modeling_qwen2.Qwen2Model.forward, "_orig", modeling_qwen2.Qwen2Model.forward)

    def patched_model_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs,
    ):
        is_cuda_tensors = getattr(input_ids, "is_cuda", False) and getattr(attention_mask, "is_cuda", False)
        can_prune = (
            getattr(self, "training", False)
            and input_ids is not None
            and attention_mask is not None
            and inputs_embeds is None
            and is_cuda_tensors
            and getattr(input_ids, "ndim", 0) == 2
            and getattr(attention_mask, "ndim", 0) == 2
            and input_ids.shape == attention_mask.shape
            and not getattr(attention_mask, "is_floating_point", lambda: False)()
            and past_key_values is None
        )

        if not can_prune:
            return orig_model_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs,
            )

        B, orig_S = input_ids.shape
        if orig_S <= 1 or B <= 0:
            return orig_model_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs,
            )

        # Single batched GPU->CPU transfer for max length, valid token count, and right-padding check
        seq_lens = attention_mask.sum(dim=-1)
        max_len_t = seq_lens.max()
        sum_len_t = seq_lens.sum()
        is_right_t = (attention_mask[:, :-1] >= attention_mask[:, 1:]).all().to(seq_lens.dtype)
        stats = torch.stack([max_len_t, sum_len_t, is_right_t]).cpu().tolist()
        max_len, n_valid, is_right_padded = int(stats[0]), int(stats[1]), bool(stats[2])

        if not is_right_padded or max_len <= 0 or max_len > orig_S:
            return orig_model_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs,
            )

        # Truncate input_ids, attention_mask, and position_ids to max_len only if max_len < orig_S
        if max_len < orig_S:
            input_ids_pruned = input_ids[:, :max_len]
            attention_mask_pruned = attention_mask[:, :max_len]

            pos_ids_pruned = position_ids
            if position_ids is not None:
                if getattr(position_ids, "ndim", 0) == 2 and position_ids.shape[1] == orig_S:
                    pos_ids_pruned = position_ids[:, :max_len]
                elif getattr(position_ids, "ndim", 0) == 3 and position_ids.shape[2] == orig_S:
                    pos_ids_pruned = position_ids[:, :, :max_len]

            kw = dict(kwargs)
            if "cache_position" in kw:
                cp = kw["cache_position"]
                if cp is not None and getattr(cp, "ndim", 0) == 1 and cp.shape[0] == orig_S:
                    kw["cache_position"] = cp[:max_len]
        else:
            input_ids_pruned = input_ids
            attention_mask_pruned = attention_mask
            pos_ids_pruned = position_ids
            kw = dict(kwargs)

        total_tokens = B * max_len
        # Only unpad MLP when padding is substantial (>15%) to avoid 112 gather/scatter launches exceeding math savings
        has_valid_indices = (0 < n_valid < int(0.85 * total_tokens))
        if has_valid_indices:
            valid_mask = (attention_mask_pruned.reshape(-1) != 0)
            valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            set_current_valid_indices(valid_indices, total_tokens)

        try:
            # Pass attention_mask=None to trigger hardware-fused causal SDPA without 4D float mask
            outputs = orig_model_forward(
                self,
                input_ids=input_ids_pruned,
                attention_mask=None,
                position_ids=pos_ids_pruned,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kw,
            )
        finally:
            if has_valid_indices:
                clear_current_valid_indices()

        # If max_len < orig_S, pad last_hidden_state back to orig_S along dim 1 with zeros
        if max_len < orig_S:
            pad_len = orig_S - max_len
            if isinstance(outputs, tuple):
                hidden_states = outputs[0]
                padded = F.pad(hidden_states, (0, 0, 0, pad_len))
                outputs = (padded,) + outputs[1:]
            elif hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
                padded = F.pad(outputs.last_hidden_state, (0, 0, 0, pad_len))
                outputs.last_hidden_state = padded
                if isinstance(outputs, dict):
                    outputs["last_hidden_state"] = padded
            elif isinstance(outputs, torch.Tensor):
                outputs = F.pad(outputs, (0, 0, 0, pad_len))

            if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
                outputs.hidden_states = tuple(F.pad(h, (0, 0, 0, pad_len)) for h in outputs.hidden_states)

        return outputs

    patched_model_forward._orig = orig_model_forward
    modeling_qwen2.Qwen2Model.forward = patched_model_forward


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

    # 5. Qwen2Model (Bottleneck B: prune pad tokens & fused causal attention)
    try:
        patch_qwen2_model()
        _log("Qwen2Model.forward -> Pad token unpadding & causal attention")
    except Exception as exc:
        _log(f"Warning: Qwen2Model patch failed: {exc}")

    _APPLIED = True

