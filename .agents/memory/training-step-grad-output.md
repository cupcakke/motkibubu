---
name: trainingStep out_input_grad pattern
description: RSFAccelerator.trainingStep now accepts an optional output param for the input gradient; the old propagateEmbeddingGradients duplicate-pass function is gone.
---

trainingStep in accel_interface.zig has signature:
  trainingStep(self, inputs, targets, lr, momentum, out_input_grad: ?*FutharkArray3DF16) AccelError!f16

When out_input_grad is non-null, the gradient w.r.t. inputs (shape matching inputs) is written there instead of being freed. The caller owns it and must free it.

The old propagateEmbeddingGradients ran a full duplicate 54-layer forward+backward just to get this same gradient, then trainStepFuthark ran another full pass — 4× GPU work per step. It was removed.

**Why:** eliminated the duplicate pass and the CPU ArrayList.append loop (2.6M f16→f32 conversions replaced by @memcpy of pre-allocated []f16 slices).

**How to apply:** in trainStepFuthark, pass &input_grad_var when gpu_embedding is non-null, then call applyEmbeddingGradientsFromGrad with the result. The errdefer on the outer function handles cleanup via the input_grad_*_owned flag pattern.
