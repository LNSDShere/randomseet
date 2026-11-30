# Stage 2.6 specification — change log, v1.3 → v1.3.1

Date: 2026-11-30. Scope: `stage26_gru_spec.md` revised from v1.3 to v1.3.1 — the final accuracy cleanup of the actual v1.3 files. Three corrections and nothing else: (1) the two over-strong §D.2 mathematical statements are made one-directional; (2) the exact order of same-step activities is declared (new §D.10a), the saved-model and update-counter rules are made to follow it, and a new test covers an update due exactly when feedback arrives; (3) the layer-1 backward no longer computes (or counts) the gradient with respect to the fixed input data, whose result was discarded — all affected BPTT and EGC operation totals and the verifier are corrected. Constraints honored unchanged: no model redesign, no benchmark/mask/metric/seed/budget change, no change to any declared learning objective (the §C.5 BPTT window objective and the §D.2 surrogate scalar are functionally identical to v1.3 — the workload correction removes only work whose result nothing ever consumed), no implementation code written, no experiment run. The only executed artifact is the arithmetic verifier of Appendix B (constants and index arithmetic only; output `ALL ASSERTIONS PASSED`). **The MAC-equivalent headline changes in this revision:** 723,200 → **698,240** per token and 8.6784 × 10¹⁰ → **8.37888 × 10¹⁰** per 120k-token run (the v1.3 change log's "unchanged" statement no longer holds — see correction 3).

## 1. The three corrections

### Correction 1 — the two §D.2 statements (§D.2; wording only, no arithmetic, no test-logic change)

| Statement | v1.3 wording (defect) | v1.3.1 wording |
|---|---|---|
| Value identity | "The surrogate **value** at a variant's evaluation point equals the recorded emission-time error **iff the no-drift condition holds**" — an absolute if-and-only-if. The forward direction is guaranteed; the converse is false: under drift the recomputed value is generically different from the recorded error, but the two **scores can also match accidentally** (the update can leave this span's scalar value unchanged, or produce a coincidentally equal one). | The identity is claimed **one-directionally**: no parameter change before feedback arrives **guarantees** that the recorded and recomputed values match. Matching scores under drift remain possible by coincidence; matching scores are therefore **not evidence** of no drift, and no value comparison is ever the drift gate — the gate is the machine-checkable counter certificate, exact in the counter domain (§D.2a, §D.10a). |
| Gradient difference | "**It vanishes iff** the displacement is zero or the surrogate is flat along the segment" — again an absolute iff, and even its "only if" enumeration was incomplete (the segment-integrated Hessian-vector product can also vanish by sign cancellation along the segment). Equation (D.2) itself was correct and is **kept verbatim**. | Two directions are now stated separately: **(i)** zero displacement ($\theta_{\text{app}} = \theta^{(e)}$, no update between creation and application) ⇒ the two gradients coincide **bit-identically** (guaranteed; testable, §F.3); **(ii)** **the difference between two learning directions can be zero even when the model's parameters changed** — the integral (D.2) vanishes under drift when the surrogate is flat along the segment in the displacement direction (integrand identically zero) and can also vanish by cancellation. A zero runtime difference under drift is recorded as such (§F.3 S4), is not by itself a failure, and is **never evidence that parameters did not change** — drift detection belongs to the counter certificate. Generically the difference is nonzero under drift (probability 1 under continuous update distributions); this expectation is what §F.3 S4 asserts, with the two FD checks as the binding exactness assertions. |

Consistency updates driven by correction 1: §D.6's "The runtime comparison therefore requires a nonzero difference exactly when an update occurred after creation" is replaced by the two-sided honest statement (bit-identity guaranteed when no update occurred; generically-nonzero-but-possibly-zero under drift); §F.3 S4's "must differ" and the historical-weight bullet's "must differ from both" are softened to expected-to-differ with the FD checks binding; §D.2a's certificate paragraph now marks the certificate exact **in the counter domain** (scores are never the gate). No test became weaker: every exactness assertion is and remains an FD check or a counter assertion.

### Correction 2 — the exact per-step processing order (new §D.10a, D20; §D.2a, §D.5, §D.10 sharpened; new tests)

v1.3 left the relative order of same-step activities implicit. §D.10a now fixes it, and every rule that reads a snapshot, a counter, or a cap follows it:

1. **Record** — the forward cells and heads process the new token; the step record (§D.5) is written into the ring slot, including the update-counter sidecar = the counter **before that step's update phase**.
2. **Apply due updates** — pending events with $t_{\text{app}} \le$ now, ascending $t_{\text{app}}$: certificate → chain → Adam step (counter +1 per applied step; freed pending slots immediately reusable).
3. **Receive feedback and save the model** — errors with $t_{\text{err}}$ = now are computed from the fresh record; events are emitted; the 28-tensor snapshot $\theta^{(e)}$ is acquired = the **post-update-phase** vector; the creation counter is the post-update-phase value.

Consequences now explicit: an update due **exactly when feedback arrives** is applied before the new event's snapshot — the saved model is the post-update vector, the creation counter exceeds the span sidecars, and the certificate **must fail** (forcing the canonical recompute, which is exact at the post-update snapshot); the certificate window is exactly "no applied Adam step in the update phases of steps $t{-}K{+}1 \dots t_{\text{err}}$" (inclusive of $t_{\text{err}}$); BPTT has no per-step update phase (its only mutation is the per-window Adam step of §C.5a step 5); cap checks run after same-step applications free slots. Synchronized: §D.2a timeline row 3 ("then live" defined), §D.5 sidecar and creation-counter definitions, §D.10 deadline bullet (applied **in the update phase** of the first step $\ge t_{\text{app}}$), D11 and new locked decision **D20**. New tests: **§F.3 S6** (same-step coincidence: ledger order asserted; $e_2$'s snapshot equals the post-update vector bit-identically; creation counter exceeds span sidecars by exactly 1; certificate fails; recompute passes FD at $\theta^{(e_2)}$; paired control one step later — certificate passes, fast path bit-identical to the recompute) and **§F.5 item 8** (lifecycle-level ledger order and snapshot identity). No arithmetic changed.

### Correction 3 — the layer-1 input adjoint is neither computed nor counted (§C.4, §D.3, §D.6, §E.3, §F.8, Appendix B)

**Decision: the work is not required and is skipped ("prefer skipping work that has no use").** In the two-layer backward, layer 1's (C.6) output differentiates with respect to the **input data** $x_\tau$ — fixed stream tokens, a leaf of every declared objective, with no upstream parameters to receive the gradient. v1.3 explicitly discarded that result (§C.4: "is discarded") while its §E.3 totals still counted the three $W^{(1)T}$ matvecs ($3HI$ = 24,960 `mm_mac`) and the $2H$ input-adjoint sums (256 `ew_add`) per layer-1 backward step — counted work with no consumer. v1.3.1 declares the layer-1 input adjoint **not computed** in the BPTT backward, in the EGC layer-1 chain steps (§D.3), and in the fast-path/recompute chain arithmetic alike. **Layer 2 is untouched**: its (C.6) output is the cross-layer seed $g^{(1)}_\tau \mathrel{+}= \partial L/\partial a^{(2)}_\tau$, through which information must pass back to layer 1 — those matvecs and sums are required and remain counted. All skipped work is `mm_mac` + `ew_add` only; `ew_mul`, `div`, `nonlinear`, `vec_reduce`, `rank1_mul`, `rank1_add` are unchanged.

Affected totals (all recomputed and asserted by the v1.3.1 verifier):

| Quantity | v1.3 | v1.3.1 |
|---|---:|---:|
| Layer-1 backward per step: mm_mac | 90,496 ($4H^2 + 3HI$) | **65,536** ($4H^2$) |
| Layer-1 backward per step: ew_add | 1,536 ($12H$) | **1,280** ($10H$) |
| Per-token mm_mac | 493,056 (bwd 262,912) | **468,096** (bwd **237,952**) |
| Per-token MAC-equivalents | 723,200 | **698,240** |
| Per-token ew_add | 8,204 | **7,948** |
| 120k-run MAC-equivalents | 8.6784 × 10¹⁰ | **8.37888 × 10¹⁰** |
| 120k-run ew_add | 9.8448 × 10⁸ | **9.5376 × 10⁸** |
| Extension share of run total | 0.160% | **0.166%** |
| EGC chain step, layer-1-only (MAC-equiv) | 164,608 | **139,648** |
| EGC chain step, both layers (MAC-equiv) | 377,600 | **352,640** (mm_mac 180,224; ew_add 2,816) |
| VP per-event, certified fast path (L1/L2/CE) | 15,819,008 / 36,282,368 / 36,266,240 | **13,422,848 / 33,886,208 / 33,870,080** |
| VP per-event, recompute = A total (L1/L2/CE) | 22,942,080 / 52,850,688 / 52,826,496 | **20,545,920 / 50,454,528 / 50,430,336** |
| VP ew_add per event (L1/L2/CE) | 147,586 / 295,168 / 295,042 | **123,010 / 270,592 / 270,466** |

Unchanged by design: all rank1_mul/rank1_add figures (the parameter-gradient outer products and their accumulations are required), all ew_mul figures, span-recompute (forward) costs, forward-head costs, Adam (OC-8) rates and totals, OC-9 reporting, the memory bounds of §E.2/§E.2a (the skip removes compute, not memory), the optimizer/sparse-set sizes (D17), and the wall-clock ESTIMATE range (0.5–3 minutes — the 3.4% compute reduction is far inside its stated precision). §F.8 now asserts the layer-1 closed forms (65,536 / 1,280) and the corrected dual per-event totals; the verifier's docstring records every old→new pair.

## 2. Consistency updates (beyond the three corrections)

1. **Header and status:** version 1.3.1; status row rewritten ("final accuracy cleanup of v1.3", three corrections enumerated); revision-inputs row leads with v1.3 and the accuracy-cleanup instruction.
2. **Locked decisions:** new **D20** (per-step processing order, with its consequences and test pointers); D19 gains the §D.10a snapshot-ordering clause. §0.2 "Resolved" extended with the v1.3.1 resolutions.
3. **Appendix B:** intro paragraph extended with the v1.3.1 assertions; the embedded listing is **byte-identical** to the executed verifier (checked at build time).
4. Unchanged on purpose: benchmark, episode structure, mask (B.5), metrics and references (§G.2), seeds and streams (D13, D15, D16), budget (120,000 tokens), window policy ($T_w = 256$), learning objectives (§C.5 BPTT window objective; §D.2 surrogate scalar), §D.4 update routing, D17 sparse sets, D18/OC-8 Adam counts, OC-1…OC-11 conventions (the skip is an application of the existing taxonomy, not a convention change), $K_{\min} = 65$ and the credit-span indexing, the v1.3 EGC-VP design (D11/D19, §D.2a, §D.6, §E.2a — memory bounds unchanged), the 14 chain-read-store analysis, and every UNVERIFIABLE/UNRESOLVED marking of §0.2–§0.4.

## 3. What was checked

- The verifier (`scripts/verify_stage26_counts.py`, v1.3.1) was executed: every corrected figure is recomputed from closed forms and asserted integer-exactly; output ends `ALL ASSERTIONS PASSED` (full output in `verification/verifier_output.txt`).
- The Appendix B embedded listing is byte-identical to the executed script (build-time check).
- The v1.3 checkpoint (ZIP and tree) is preserved byte-for-byte; the v1.3.1 archive contains a verified byte-identical copy of the full v1.3 checkpoint tree (`diff -r` against a fresh extraction of `stage26_revision_v1.3_checkpoint_20261130.zip`, whose own SHA-256 is recorded in `README_CHECKPOINT.md`), and all inner manifests verify.
- Internal consistency sweep: no v1.3 figure that this revision supersedes remains anywhere in the v1.3.1 spec (§E.3 tables, per-token/per-run paragraphs, EGC per-event tables, §F.8, Appendix B all carry the corrected values, with the old values kept only as labeled "was" references).

## 4. What remains untested

- Everything implementation-level: the entire §F test plan (including the new S6 and §F.5 item 8) is a specification-level test definition — no test code exists, no test was executed, and no implementation can fail or pass anything yet.
- The corrected operation totals are **declared accounting, not measurements**: no run has been executed, so no measured op counts, wall-clock, memory, event rate, certificate-outcome rate, or fast-path hit rate exist.
- The §E.2/§E.2a memory bounds remain upper-bound estimates; the 4 GB laptop constraint remains unmeasured (master §2.10).
- The §D.10a order is a declared design choice; its interaction with the unresolved deadline distribution (O-1) remains as open as in v1.3.

## 5. What this revision did not do

- No Stage 2.6 implementation code (`egc_nn260.py`, tests, driver, aggregator) was created or modified; the §F suites (including S6) are test *plans*, not code.
- No experiment was run, no pilot launched, no learning-capability claim made.
- No change to the model design, benchmark, scores/references, seeds, learning goals, or training budget; no change to any Stage 2.5.2-related UNVERIFIABLE/UNRESOLVED marking; no Stage 2.5.2 file was searched for.
- v1.3 and all earlier checkpoints were not modified — byte-for-byte preserved (verified at build time).

## 6. Deliverables of this work unit

1. `stage26_gru_spec_v1.3.1_revised.md` — the complete revised specification (the review candidate).
2. `CHANGE_LOG_v1.3_to_v1.3.1.md` — this document.
3. `scripts/verify_stage26_counts.py` — the materialized Appendix B verifier, v1.3.1 (byte-identical to the Appendix B listing).
4. `verification/verifier_output.txt` — full verifier output (2026-11-30, `ALL ASSERTIONS PASSED`).
5. A new checkpoint ZIP (`stage26_revision_v1.3.1_checkpoint_20261130.zip`) containing the above, the manifest, and the README, with the complete v1.3 checkpoint preserved byte-identically inside it (see `README_CHECKPOINT.md` in the archive).
