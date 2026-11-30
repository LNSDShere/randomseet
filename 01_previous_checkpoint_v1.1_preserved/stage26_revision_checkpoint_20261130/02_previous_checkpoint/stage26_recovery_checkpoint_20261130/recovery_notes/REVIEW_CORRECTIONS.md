# Outstanding Stage 2.6 Specification v1 Corrections

These are review instructions already issued. They are not evidence that GLM has fixed them.

1. **GRU reset-gate K=1 derivatives:** The reset gate affects the candidate through the full dense matrix. Define `u_r = r*(1-r)*h_prev*(U_n.T @ g_n)` and use `grad_b_r=u_r`, `grad_W_r=outer(u_r,a)`, `grad_U_r=outer(u_r,h_prev)`. Add tests that fail for the diagonal-only formulation.
2. **Copy-64 indexing:** Re-derive the write/read distance from the exact episode indices, mask, and `x[t+1]` targets. Account for the last active position targeting the next episode. Recompute minimum inclusive chain length and BPTT coverage; do not change benchmark semantics.
3. **EGC objective:** Reconcile frozen records with chain differentiation. Define the scalar objective, the constants, recorded activations, and differentiable quantities. EGC-A must not be described as an exact gradient of a scalar objective without proof.
4. **TBPTT boundary continuity:** Compare Stage 2.5.2 carry-correction objective against frozen-leaf TBPTT. Recover original equations/source if possible. Otherwise explicitly mark objective continuity unresolved and obtain owner approval before adopting the changed objective.
5. **BPTT timing:** Specify forward computation, look-ahead targets, window update, carry state, and parameter versioning precisely when Adam updates between windows.
6. **Pilot gate:** Outcomes must be exhaustive. Explicitly distinguish uniform-65 chance (~0.015385), the 3x chance gate (~0.046154), and the constant-symbol predictor (~0.125).
7. **Operation accounting:** Provide complete per-category accounting, including rank-one additions and loss/reduction operations. Keep matrix MACs separate from vector operations. Replace tautological assertions with actual invariant checks.
8. **Legacy settings:** Resolve old optimizer, masking, alignment, validation-state, seeding, threshold/stability, EGC-A and clipping semantics from original source only. If source is unavailable, declare new choices and their provenance; do not claim legacy equivalence.

No experiment code or pilot should be authorized until the revised specification is reviewed and approved.
