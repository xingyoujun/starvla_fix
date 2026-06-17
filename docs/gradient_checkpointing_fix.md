# Gradient Checkpointing Fix (Qwen2.5-VL / Qwen3-VL backbones)

This note documents a bug where **gradient checkpointing (GC) silently did nothing**
on the Qwen-VL backbones under `transformers 4.57.x`, plus two closely-related
hidden-state bugs surfaced while fixing it. Together these made VLA training either
waste VRAM (no real GC) or crash outright.

## TL;DR

| # | Bug | Symptom | Fix |
|---|-----|---------|-----|
| 1 | GC never runs in the text-model layer loop | `gradient_checkpointing_enable()` returns success but VRAM is unchanged (GC saves ~1 GB instead of tens of GB) | Monkey-patch the text model's `forward` to call `_gradient_checkpointing_func` per layer (`_apply_gc_patch_qwen3vl` / `_apply_gc_patch_qwen25vl`) |
| 2 | Qwen3-VL does not propagate `hidden_states` | `output_hidden_states=True` ⇒ `outputs.hidden_states` is `None` | Forward hook captures the backbone's last hidden state and attaches it as `outputs.last_hidden_state` |
| 3 | `QwenOFT` read `hidden_states[-1]` | `TypeError: 'NoneType' object is not subscriptable` at the first forward | Use `outputs.last_hidden_state` instead |

## Bug 1 — GC enabled but not executed (the main issue)

In `transformers 4.57.x`, `Qwen3VLTextModel` / `Qwen2_5_VLTextModel` advertise
`supports_gradient_checkpointing = True`, and calling
`model.gradient_checkpointing_enable()` correctly sets
`self.gradient_checkpointing = True` and installs `self._gradient_checkpointing_func`.

**But the text model's `forward()` layer loop never calls
`_gradient_checkpointing_func`** — it just calls each `decoder_layer(...)` directly.
So activations for all decoder layers are kept for the backward pass and GC is a
no-op. Observed effect during debugging: ZeRO-2 with `GC=true` used **67 GB**/GPU vs
**68 GB** with `GC=false` — i.e. GC "saved" ~1 GB when it should save tens of GB.

### Fix
`starVLA/model/modules/vlm/QWen3.py` and `QWen2_5.py` add
`_apply_gc_patch_qwen3vl()` / `_apply_gc_patch_qwen25vl()`. These replace the
text-model **instance** `forward` with an equivalent loop that routes each decoder
layer through the checkpoint function when GC is active and the module is training:

```python
gc_enabled = self.gradient_checkpointing and self.training
gc_func = getattr(self, "_gradient_checkpointing_func", None) if gc_enabled else None
for layer_idx, decoder_layer in enumerate(self.layers):
    if gc_func is not None:
        hidden_states = gc_func(decoder_layer.__call__, hidden_states, ...)
    else:
        hidden_states = decoder_layer(hidden_states, ...)
```

The patch is applied at model-init when the YAML enables GC, and again by the
trainer as a safety net (see "How GC is turned on" below).

## Bug 2 — `hidden_states` not propagated by Qwen3-VL

`Qwen3VLCausalLMOutputWithPast` does not carry `hidden_states`, so even with
`output_hidden_states=True` the field is `None`. The action head needs the
backbone's last-layer representation.

### Fix
The VLM wrappers register a **forward hook** on the inner backbone that captures its
last hidden state and attaches it to the output as `last_hidden_state` — without
materialising all 36 layers' hidden states (which also wasted ~1.5 GB). The patched
text-model `forward` above likewise returns `BaseModelOutputWithPast(last_hidden_state=...)`.

Consumers must read `outputs.last_hidden_state`, never `outputs.hidden_states[-1]`.

## Bug 3 — `QwenOFT` used the broken accessor

`QwenGR00T` was already migrated to `last_hidden_state`, but `QwenOFT` still used
`qwenvl_outputs.hidden_states[-1]` in **both** `forward()` and `predict_action()`.
With Qwen3-VL that is `None` → `TypeError` on the first step. Fixed to
`qwenvl_outputs.last_hidden_state` in both places.

## How GC is turned on

Control GC via the framework config (model-init time), **not** the dead
`trainer.gradient_checkpointing` flag:

```yaml
framework:
  qwenvl:
    enable_gradient_checkpointing: true   # enables + applies the layer-loop patch
```

Two extra correctness details handled in `starVLA/training/train_starvla.py`
(`prepare_training`):
- After `from_pretrained` the VLM is in **eval** mode; `model.train()` is called so
  `self.training` is `True` and GC actually activates.
- A trainer-side fallback also enables GC + applies the patch when
  `trainer.gradient_checkpointing` is set but the framework flag was not, so older
  YAMLs still benefit.

## Files changed

| File | Change |
|------|--------|
| `starVLA/model/modules/vlm/QWen3.py` | `_apply_gc_patch_qwen3vl` + hook-based `last_hidden_state` + enable on `enable_gradient_checkpointing` |
| `starVLA/model/modules/vlm/QWen2_5.py` | `_apply_gc_patch_qwen25vl` + hook-based `last_hidden_state` + enable |
| `starVLA/model/framework/VLM4A/QwenGR00T.py` | reads `last_hidden_state`; VRAM profiling helpers |
| `starVLA/model/framework/VLM4A/QwenOFT.py` | **Bug 3 fix**: `hidden_states[-1]` → `last_hidden_state` (forward + predict_action) |
| `starVLA/training/train_starvla.py` | GC propagation, explicit patch call, `model.train()` after load |
| `starVLA/training/train_starvla_cotrain.py` | same GC propagation in the cotrain trainer |

## Verification

- **GC active**: `decoder_layer[0].gradient_checkpointing == True` after
  `enable_gradient_checkpointing: true` + `model.train()`.
- **Memory** (single-GPU smoke, bs=4, Qwen3-VL-4B): GC on = **17.2 GB** vs off =
  **18.8 GB** peak. The gap is small at this batch/sequence but real, and grows with
  batch size and sequence length; the key point is GC is now genuinely executed
  rather than being a no-op.
- **End-to-end**: 8-process ZeRO-2 training runs to completion with `action_loss`
  decreasing and no `NoneType`/`hidden_states` crashes.
