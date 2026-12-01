# Stage 2.6 — GRU Architecture Specification and Derivative Plan

| Field | Value |
|---|---|
| Document | `stage26_gru_spec.md`, version 1.3.5, 2026-11-30 |
| Status | **DRAFT — revision 1.3.5 (adjoint-recursion correction), returned for review.** Supersedes v1.3.4 as the review candidate. One narrow correction, nothing else: the **(C.5) n-path carry-adjoint term**, found during the BPTT-first implementation work unit's §F.2/F4-MW-1 finite-difference checks (2026-11-30). The v1.3.4 (C.5) printed $U_n^T(r_t \odot \bar g^{n}_t)$ for the n-path contribution to the carried adjoint; the transpose of the (verified) one-step Jacobian (C.1) requires $\mathrm{diag}(r_t)$ to act **after** $U_n^T$ — the carried contribution is $r_t \odot (U_n^T \bar g^{n}_t)$ — so the printed form is wrong whenever $U_n$ has off-diagonal mass, and the BPTT Gate 0 gradient checks (FD against the declared objective) cannot pass with it. The corrected form shares the single $U_n^T \bar g^{n}$ matvec per layer step between (C.4) and the (C.5) carry term, so the per-layer-step backward costs $3H^2$ `mm_mac` (not $4H^2$): §D.3, §D.6, §E.3, §F.8-OPC-1/2 and the Appendix B verifier are updated to the corrected counts (every changed number recomputed and re-asserted; verifier re-run, `ALL ASSERTIONS PASSED`). **No change** to the architecture (§A), the declared objectives, the benchmark, masks, metrics, reference points, seeds, thresholds, the 120,000-token budget, the gate split (BPTT Gate 0 / EGC correctness gate, §G.5), Gate 1 and its five bands, the pilot protocol (§G.4), the per-token elementwise (`ew_add`/`ew_mul`/`div`/`nonlinear`/`vec_reduce`) and rank-1 counts, the parameter count (231,363), the EGC event machinery (§D), the VP snapshot bounds (§E.2a), §D.10a, or the (C.1) Jacobian, (C.6) and (C.7)–(C.9). The v1.3.4 gate split, the v1.3.3 S7 correction, the v1.3.2 tie-break and §D.2 cautious statement, the v1.3 EGC-VP resolution, and all earlier structures are unchanged. The BPTT implementation (separate work unit) is built against this revision. |
| Scope | Items A–G of master context §42. Copy-64 first (master §36). NTP and Shakespeare deferred (§H). |
| Revision inputs | v1.3.3 and the narrow sequencing-correction instruction on those actual files (2026-11-30: the §G.5 BPTT Gate 0 / EGC correctness gate split and the §F.4/§F.6–§F.9 registry IDs); v1.3.2 and the final-correction instruction on those actual files (2026-11-30: the §F.3 S7 gradient-comparison requirement); v1.3.1 and the second accuracy-cleanup-pass instruction on those actual files (2026-11-30: the ordering of tied application times and the §D.2 genericity wording); v1.3 and the final accuracy-cleanup instruction on those actual files (2026-11-30: the two §D.2 statements, the same-step event order, and the counted-but-discarded layer-1 input-adjoint workload); v1.2 and the independent review of those actual files (the EGC-VP exactness correction, 2026-11-30); v1.1 and the follow-up review of those actual files (five residual corrections, 2026-11-30); the ChatGPT review corrections (`03_review/STAGE26_REVIEW_CORRECTIONS_REQUIRED.md`, items 1–8, addressed in v1.1); the Stage 2.6 restart bundle (authoritative handoff); and the project-owner instruction of 2026-11-30: Stage 2.5.2 file recovery is abandoned, source-unavailable decisions remain explicitly unresolved, no historical behavior may be invented. |
| Compliance | No benchmark, mask, metric, seed, or budget change. Every estimate is labeled ESTIMATE. No laptop-hardware claim is made. No learning-capability claim is made anywhere in this document. **No equivalence, continuity, or parity claim to Stage 2.5.2 behavior is made anywhere in this document; every such question is marked UNVERIFIABLE or UNRESOLVED (§0.4).** |

**How to read this document.** Sections §A–§G correspond one-to-one to the required deliverable items A–G in master §42. Section §0 lists the decisions locked for implementation, the open items — now separated into pilot-critical and EGC-only groups with their UNRESOLVED status — and the provenance statement §0.4 on source unavailability. Equation numbers are referenced throughout. The verification script whose output backs every number is listed in Appendix B and exists at `scripts/verify_stage26_counts.py`. Revision markers "v1.3.4" flag the sections changed in the current round (the narrow sequencing correction: the §G.5 BPTT Gate 0 / EGC correctness gate split with the exact test-to-gate mapping and the §F.4/§F.6–§F.9 registry IDs); "v1.3.3"/"v1.3.2"/"v1.3.1"/"v1.3"/"v1.2"/"v1.1" markers are retained from the previous rounds for provenance; the full map is in the companion change logs (`CHANGE_LOG_v1.0_to_v1.1.md`, `CHANGE_LOG_v1.1_to_v1.2.md`, `CHANGE_LOG_v1.2_to_v1.3.md`, `CHANGE_LOG_v1.3_to_v1.3.1.md`, `CHANGE_LOG_v1.3.1_to_v1.3.2.md`, `CHANGE_LOG_v1.3.2_to_v1.3.3.md`, `CHANGE_LOG_v1.3.3_to_v1.3.4.md`).

---

## §0 Locked decisions and open items

### §0.1 Locked decisions

These are locked for implementation unless the review overturns them. Each is stated so that overturning it has a well-defined effect.

| ID | Decision | Value |
|---|---|---|
| D1 | GRU cell convention | Exactly the master §24 candidate: reset applied to $h_{t-1}$ **before** the recurrent matrix ($U_n(r_t \odot h_{t-1})$); $z_t$ gates the **previous** state ($z_t = 1$ means keep $h_{t-1}$); candidate activation $\tanh$. See (A.1)–(A.4). |
| D2 | Bias convention | One joint bias vector per gate (applied once to the summed input + recurrent preactivation). No separate recurrent biases. Parameter count in §A.6 is conditional on this. |
| D3 | Matrix orientation | Column-vector mathematics: $W_g \in \mathbb{R}^{H \times I}$, $U_g \in \mathbb{R}^{H \times H}$, preactivation $= W_g a_t + U_g h_{t-1} + b_g$. A row-batched NumPy layout is permitted only if it passes the forward-equivalence test (§F.1). |
| D4 | Stack | Layer 1 input $a^{(1)}_t = x_t$ (one-hot, 65). Layer 2 input $a^{(2)}_t = h^{(1)}_t$. No layer normalization, no dropout, no other additions (master §40). |
| D5 | Heads | Five heads unchanged from Stage 2.5.2 semantics: V1, V14, V2, V24, C. Token-space outputs stay 65 wide (IDs 0–8 used on Copy-64; 9–64 inactive) to preserve metric definitions and chance references. |
| D6 | Losses | Masked $\tfrac12\lVert\cdot\rVert^2$ regression for V1/V14/V2/V24; masked cross-entropy (nats) for C; $\lambda_{\text{aux}} = 1.0$; all targets are stop-gradient constants, $\mathrm{sg}[\cdot]$. |
| D7 | Aux-head mask on Copy-64 | Default: the same answer-block mask as C for all five heads (rationale in §B.4; open item O-3). |
| D8 | BPTT boundary | Frozen-leaf TBPTT, window $T_w = 256$, windows tile the stream at offsets that are multiples of $T_w$; one optimizer step per window; **no** gradient term crosses a boundary. **Continuity with the Stage 2.5.2 carry-correction objective is UNVERIFIABLE (§0.4, O-8): frozen-leaf is adopted as a new declared objective and requires explicit project-owner approval before implementation.** Exact window/update timeline: §C.5a. |
| D9 | EGC local objective | $K$-step frozen-record surrogate under the §D.2 definition (v1.3: recomputed span from the frozen floor, one scalar objective, two evaluation points; §D.2a for the evaluation-point mechanics). Recommended $K = 96$ — it reaches the write cell with margin $31$ over $K_{\min} = 65$ (§D.7); inherited-style $K = 32$ retained as the documented diagnostic that structurally cannot train write cells (open item O-11). |
| D10 | Event timing | Inherent target delay $d \in \{1, 4\}$ per channel; additional randomized deadline delay $\Delta \sim \text{Uniform}\{1,\dots,16\}$; per-queue pending cap 32; overflow drops the new event, counted (open item O-1). |
| D11 | Versioning (v1.3) | EGC-VP snapshots, per event, the **complete 28-tensor parameter vector** at event creation ($t_{\text{err}}$; COW-shared generations, §D.6) and evaluates the **exact emission-point gradient** of the §D.2 surrogate by recomputing the span from the frozen floor under that snapshot; the recorded-activation fast path is permitted **only** under a machine-checkable no-drift certificate (per-slot update counters, §D.5, §D.2a), in which case it is bit-identical to the recompute. EGC-A evaluates the **exact application-point gradient of the same surrogate** via full span recompute under the live weights (review-sanctioned option). The variants differ in evaluation point and in every matrix read; they are not quietly equivalent. What the *old* Stage 2.5.2 EGC-A computed remains UNVERIFIABLE (O-9, §0.4). |
| D12 | Optimizer | Adam ($\beta_1=0.9$, $\beta_2=0.999$, $\varepsilon=10^{-8}$), $\mathrm{lr}=10^{-3}$, identical for all three systems; EGC delayed updates enter Adam at application time with sparse-step semantics (D17) (§D.9; open item O-2). |
| D13 | Initialization | Xavier-uniform for all matrices; $b_z = +1.0$, $b_r = b_n = 0$, head biases $0$; locked RNG draw order (§G.4; open item O-10). |
| D14 | Numerical guards | No gradient clipping by default. EGC discards (and counts) events with non-finite chain gradients or chain $\ell_2$ norm $> 10^{12}$. BPTT skips (and counts) windows with non-finite loss or gradient. All counters surface in run JSON. |
| D15 | Numerics and streams | float64 everywhere; single-threaded BLAS; dense one-hot matvecs (no embedding-slice shortcut, for op-accounting comparability); training stream from `Generator(PCG64(1000+seed))`, validation stream fixed from `Generator(PCG64(12345))` (open items O-5, O-7). |
| D16 | Lookahead targets and stream length | Window $j$'s aux targets at $t + d$ beyond the window's right edge are produced by a 4-cell **layer-1-only** forward extension under the same parameters $\theta_j$; the extension's applications are discarded and re-processed by the next window. Training stream length = budget + 4 = 120,004 tokens; exactly 120,000 tokens are trained (§C.5a). |
| D17 | Sparse Adam application | An EGC event's Adam step includes exactly the parameters on that event's gradient path (§D.4 table); every other parameter, and its Adam moments, is untouched by that step (§D.9). |
| D18 | Adam update equation (v1.2) | Exact declared form (OC-8, α_t form): $m \leftarrow \beta_1 m + (1{-}\beta_1) g$; $v \leftarrow \beta_2 v + (1{-}\beta_2)\, g^2$; $\theta \leftarrow \theta - \alpha_t\, m/(\sqrt{v} + \hat\varepsilon)$ with $\alpha_t = \eta\sqrt{1-\beta_2^t}/(1-\beta_1^t)$, $\hat\varepsilon = \varepsilon\sqrt{1-\beta_2^t}$; $t$ is the per-tensor update count (§D.9). Elementwise equal to Kingma–Ba Algorithm 1. Per-element primitive cost: 6 `ew_mul` + 4 `ew_add` + 1 `div` + 1 `nonlinear`. |
| D19 | EGC-VP exactness mechanism (v1.3) | Design option A of §D.2a: the declared §D.2 surrogate is preserved as a single-parameter scalar objective; its VP evaluation point is the full parameter vector snapshotted at event creation ($t_{\text{err}}$; the snapshot and its creation counter follow the per-step order of §D.10a); the gradient is computed by the canonical span recompute from the frozen floor under the snapshot; the recorded cache is trigger evidence and a verification reference, never a substitute for the recompute except under the certified no-drift condition (Propositions 1–2, §D.2a). Options B (time-indexed historical-parameter objective) and C (update-timing restriction) are derived and rejected in §D.2a. |
| D20 | Per-step processing order (v1.3.1; v1.3.2 tie-break) | Within one processing step of an EGC system the fixed order is: (1) **record** — forward cells and heads process the new token and write the step record with its update-counter sidecar (the counter value before that step's update phase); (2) **apply due updates** — pending events with $t_{\text{app}} \le$ now, ascending $t_{\text{app}}$, ties broken by ascending unique event ID, applied strictly sequentially (each update sees the parameters left by the previous update in the same phase), each: certificate → chain → Adam step (counter +1 per applied step; freed pending slots reusable by this step's emissions); (3) **receive feedback and save the model** — errors with $t_{\text{err}}$ = now are computed, events emitted, and the 28-tensor snapshot $\theta^{(e)}$ acquired — the post-update-phase vector, with the creation counter recorded post-update-phase. Consequences (§D.10a): an update due exactly when feedback arrives lies inside the new event's certificate window (certificate must fail → canonical recompute); tied application times are resolved by ascending unique event ID with strictly sequential application (§F.3 S7); the BPTT system has no per-step update phase — its only mutation is the per-window Adam step of §C.5a step 5. Tested: §F.3 S6–S7, §F.5 items 8–9. |

### §0.2 Open items

**Status after this revision.** The Stage 2.5.2 implementation source is unavailable and its recovery was abandoned by owner decision (2026-11-30; §0.4). Every item below that would originally have been closed by transcribing that source is **UNRESOLVED — owner decision required**; its declared default is a NEW Stage 2.6 design choice, not a transcription, and no equivalence to Stage 2.5.2 behavior is claimed for it. Pilot-critical and EGC-only items are separated, per review correction 8.

**Pilot-critical (BPTT) items — must be settled (by owner confirmation of the default or an alternative) before implementation:**

| ID | Item | Declared default (new choice) | Status / what closes it |
|---|---|---|---|
| O-4 | Old BPTT window alignment (arbitrary tiling vs episode-aligned) | D8: arbitrary tiling at multiples of $T_w$ | UNRESOLVED — continuity UNVERIFIABLE; owner confirms default or selects episode-aligned |
| O-5 | Validation-state policy on Copy-64 (fresh state per episode vs continuous) | §G.4: fresh zero state per validation episode | UNRESOLVED; owner confirms default |
| O-7 | Validation-stream seeding (fixed vs per-training-seed) | D15: fixed seed 12345 for all runs | UNRESOLVED; owner confirms default |
| O-10 | $b_z = +1.0$ initialization (keep-gate bias) | D13: $b_z = +1$; trade-off stated in §G.4 | UNRESOLVED; owner confirms default or prefers all-zero biases |
| O-12 | Gradient clipping policy | D14: no clipping; discard/count guards only | UNRESOLVED; owner confirms default or mandates clipping (then it must be identical across all three systems and documented) |
| O-8 | Boundary objective: this spec's pure frozen-leaf TBPTT vs the old Stage 2.5.2 carry-correction TBPTT (which, per master §16, included carry-gradient terms with emission-time snapshots) | Frozen-leaf TBPTT adopted as a **new declared objective** (§C.5, §C.5a); no carry-gradient terms | **UNVERIFIABLE continuity — explicit owner approval of the changed objective required before implementation** (§G.5 precondition 2) |

**EGC-only items — do not gate the BPTT pilot; must be settled before EGC implementation and the equal-budget comparison:**

| ID | Item | Declared default (new choice) | Status / what closes it |
|---|---|---|---|
| O-1 | Semantics and parameters of the old event machinery: meaning of $K_c$, $K_{\max}$, queue caps, deadline distribution | D10 values used as declared defaults | UNRESOLVED — continuity UNVERIFIABLE; owner confirms defaults or supplies the old semantics |
| O-2 | Optimizer parity: did old BPTT and old EGC use the same optimizer and lr? How were EGC delayed updates optimized? | D12/D17: Adam for all three; application-time sparse steps | UNRESOLVED; owner confirms; no parity claim is made |
| O-3 | Aux-head masking and weighting on Copy-64 in the old implementation | D7: answer-block mask for all heads, $\lambda_{\text{aux}}=1$ | UNRESOLVED; owner confirms default with its §B.4 rationale |
| O-6 | Old adaptive-threshold / histogram / stability-statistics formulas | §D.8 fixes only the data structures (fixed arrays); formulas deferred to implementation | UNRESOLVED; formulas will be declared anew at implementation stage (they cannot be "transcribed") |
| O-9 | EGC-A semantics: old EGC-A may have been a hybrid (emission-time residual + current-weight backbone) | New definition adopted per the review-sanctioned option: exact application-point gradient of the §D.2 scalar surrogate (§D.6) | Historical continuity **UNVERIFIABLE**; the new definition stands as declared; owner confirmation requested |
| O-11 | $K$ for the main comparison | D9: $K = 96$ (margin $31$ over $K_{\min}=65$); $K = 32$ kept as the documented diagnostic that cannot train write cells | UNRESOLVED; owner decision; §E numbers are given for both |

**Resolved by this revision (no longer open):** the EGC objective contradiction (review 3 → §D.2/§D.6), the Copy-64 credit-span indexing (review 2 → §D.7), the reset-gate $K{=}1$ derivatives (review 1 → §D.3), the window/update timeline (review 5 → §C.5a), the pilot-gate taxonomy (review 6 → §G.5), and operation-accounting completeness (review 7 → §E.3 and Appendix B). **Resolved in v1.2** (the follow-up review's five residual corrections): the VP version-bound derivation (→ §D.6, §E.2a), EGC per-event head-op completeness (→ §E.3), the CE backward mask accounting (→ OC-7), the exact Adam equation and its counts (→ D18, OC-8), and the EGC head-output cache schema and its memory accounting (→ §D.5, §E.2). **Resolved in v1.3** (the review of the actual v1.2 files): the EGC-VP exactness question — under online parameter drift the recorded cache is not the evaluation of the declared span surrogate at a single parameter vector, so the unconditional fast-path claim was retracted — resolved by the emission-snapshot + span-recompute design with a certified no-drift fast path (→ D11, D19, §D.2, §D.2a, §D.6), the corrected gradient-difference statement (→ §D.2), the drift counterexample suite (→ §F.3), and the recalculated snapshot memory bound (→ §E.2a). **Resolved in v1.3.1** (the final accuracy cleanup of the actual v1.3 files): the two over-strong §D.2 statements (the value identity phrased as "iff" and the gradient-difference vanishing condition phrased as "iff the displacement is zero or the surrogate is flat" — both corrected to their true one-directional form with the coincidence cases stated explicitly, → §D.2), the under-specified same-step event order (declared in §D.10a with the saved-model and counter rules derived from it, and a same-step coincidence test S6, → §F.3, §F.5, D20), and the counted-but-discarded layer-1 input-adjoint workload (skipped; affected BPTT and EGC totals corrected, → §C.4, §D.3, §D.6, §E.3, §F.8). **Resolved in v1.3.2** (the second pass of the final accuracy cleanup, on the actual v1.3.1 files): the ordering of tied application times (several events due in the same update phase are applied in ascending unique event ID, strictly sequentially — each update sees the parameters left by the previous one; → §D.10, §D.10a, D20; tests §F.3 S7, §F.5 item 9) and the over-strong genericity quantifier "probability 1 under any continuous distribution" in §D.2 (replaced by a cautious expectation statement — a nonzero gradient difference is generally expected under parameter drift but is not guaranteed; the finite-difference checks and the update-counter certificate remain the binding correctness checks; → §D.2, §D.2a, §D.6, §F.3). **Resolved in v1.3.3** (the final specification correction, on the actual v1.3.2 files): the over-strict §F.3 S7 assertion that EGC-A's tied-case gradient must differ from the control's — replaced by three requirements: EGC-A must evaluate $e_b$ using the parameter values after $e_a$ has been applied, must pass the finite-difference check at exactly those parameter values, and must record the comparison with the control gradient without treating equality as a failure (two gradients can match even when the parameters changed; → §F.3 S7, §D.2); the VP snapshot arm and all other S7 requirements are unchanged. **Resolved in v1.3.4** (the narrow sequencing correction, on the actual v1.3.3 files): the §G.5 gate-sequencing conflict — the v1.1 single Gate 0 required all §F.3–§F.9 suites to pass before Gate 1, but the §G.4/§G.7 first pilot is GRU+BPTT only and cannot pass the EGC suites (§F.3, the §F.4 snapshot tests, §F.5, and the EGC-scoped portions of §F.7–§F.9) while EGC remains unimplemented — resolved by splitting the correctness requirements into two gates, **BPTT Gate 0** (required before the BPTT-only Copy-64 pilot: §F.0, §F.1, §F.2, and the BPTT-relevant registry IDs of §F.4/§F.6–§F.9) and the **EGC correctness gate** (required before any EGC experiment or equal-budget comparison: §F.3, F4-SNP-1–3, §F.5, F6-ISO-1b, F7-MEM-1b/3/4/6b, F8-OPC-2, and F9-AGG-2/F9-AGG-3 re-exercised at full scope), with the exact test-to-gate mapping in §G.5 and explicit registry IDs for every previously mixed group; no test is weakened, deleted, or skipped — the complete registry is the union of the two gates (→ §G.5, §F.4, §F.6–§F.9). **Resolved in v1.3.5** (the adjoint-recursion correction, found during the BPTT-first implementation work unit): the (C.5) n-path carry-adjoint term applied $\mathrm{diag}(r_t)$ before the $U_n^T$ product; the transpose of the verified one-step Jacobian (C.1) requires it after ($r_t \odot (U_n^T \bar g^{n}_t)$) — the printed form is wrong whenever $U_n$ has off-diagonal mass and cannot pass the §F.2/F4-MW-1 finite-difference checks against the declared objective. The corrected form shares one $U_n^T \bar g^{n}$ matvec per layer step between (C.4) and the carry term, so the per-layer-step backward counts $3H^2$ `mm_mac` (not $4H^2$); §D.3, §D.6, §E.3, §F.8 and the Appendix B verifier carry the corrected counts (→ §C.2, §D.3, §E.3, §F.8, Appendix B).

### §0.3 Explicitly uncertain mathematical areas

1. **Chain-norm stability at $K=96$.** The old diagnostic (master §21) measured V24 chain norms up to $5.54 \times 10^{38}$ at $K=32$-class mechanics. Longer chains multiply more one-step Jacobians, so norm explosion is expected to be at least as severe. The only mitigation in this spec is discard-and-count (D14), which preserves mathematical honesty but may leave EGC with very few applied events. No fix that alters the declared local objective is proposed at spec stage.
2. **Whether the answer-block aux mask starves EGC of events** (D7 + O-3). With the default mask, EGC events exist only at the 64 answer positions per episode — of which the offset-128 position has a cross-episode target (§D.7) and its chain cannot train any write.
3. **Adam with delayed, sparse gradients** (D12, D17 + O-2): Adam moments at application time do not reflect emission-time gradient statistics, and sparse stepping means each parameter's moment update cadence is event-class-dependent. This is declared semantics, not an exactness claim.
4. **Reconstruction of the old carry-correction objective** (O-8): **UNVERIFIABLE.** The master context describes its properties (§16) but not its equations; the original source is unavailable and recovery was abandoned by owner decision (2026-11-30). It cannot be reconstructed, and this spec does not attempt to.
5. **VP fast-path hit rate and compute under drift (v1.3).** VP's per-event compute is the fast-path cost when the no-drift certificate holds and the recompute cost otherwise (§E.3); which fraction of events is drift-free depends on the realized update density and is a **measured quantity, not an assumption**. Exactness does not depend on the hit rate — both paths are exact for the declared objective (§D.2a, Proposition 2) — but the *compute total* does; it is reported from measured counts (no invented event rate, §E.3).

### §0.4 Source unavailability and provenance statement (v1.1)

1. The Stage 2.5.2 implementation bundle (`egc_nn252.py`, `test_stage252.py`, `run_stage252.py`, `aggregate_stage252.py`) is not present in the restart bundle; the historical archive `01_project_archive/stage25_project_files_original.zip` contains Stage 2.5 and Stage 2.5.1 files only (126 entries verified). Recovery was **abandoned by owner decision (2026-11-30)**, and no search was performed in this revision, per the owner's explicit instruction.
2. All statements about Stage 2.5.2 behavior in this document come from the bundle's recovery summary (`MASTER_PROJECT_CONTEXT.md`) and review notes. They are historical context, not verified source, and they are not inherited as design authority.
3. Every design element that v1.0 would have transcribed from Stage 2.5.2 source is now either (i) a **declared NEW choice** (the defaults of §0.2) or (ii) **UNRESOLVED**. No equivalence, continuity, or parity claim to Stage 2.5.2 behavior is made anywhere in this document.
4. Specifically **UNVERIFIABLE**: equivalence of frozen-leaf TBPTT to the Stage 2.5.2 carry-correction TBPTT (O-8); continuity of the event-machinery parameters (O-1); continuity of the optimizer/masking/alignment/validation/seeding/clipping semantics (O-2 … O-7, O-10, O-12); continuity of the v1.1 EGC-A/VP definitions with whatever the old implementations computed (O-9, O-11).
5. The memo-072 claims (34 tests registered/executed/passed, 24 equal-budget runs, frozen SHA prefix `d778a4cd93159f37`) and the 600k diagnostic (SHA prefix `7d16982846dcc7b9`, not part of the frozen baseline) remain historical context only. Nothing in this revision re-verifies, inherits, or merges them.

---

## §A Exact architecture

### §A.1 Notation

- Layers $\ell \in \{1, 2\}$; hidden dimension $H = 128$ for both layers.
- $x_t \in \{0,1\}^{65}$: one-hot input token at stream position $t$. Copy-64 uses IDs 0–7 (content), 8 (delimiter); IDs 9–64 exist in the matrices but never receive a target.
- $a^{(1)}_t = x_t \in \mathbb{R}^{65}$; $a^{(2)}_t = h^{(1)}_t \in \mathbb{R}^{128}$.
- $r_t, z_t, n_t, h_t \in \mathbb{R}^{128}$ per layer; $s^{r}_t, s^{z}_t, s^{n}_t$ are the corresponding gate/candidate preactivations.
- $\odot$: elementwise product. $\sigma$: logistic function. $\mathrm{sg}[\cdot]$: stop-gradient (constant).
- All vectors are column vectors in the mathematics. Matrices are stored with shape `(rows = output dim, cols = input dim)`; preactivations are $W a + U h + b$.
- dtype: float64 throughout (D15). float32 is deferred; float64 also keeps finite-difference checks clean.

### §A.2 Locked GRU cell (D1, D2)

For each layer $\ell$, with layer input $a^{(\ell)}_t$ and previous state $h^{(\ell)}_{t-1}$:

$$
s^{r,\ell}_t = W^{(\ell)}_r a^{(\ell)}_t + U^{(\ell)}_r h^{(\ell)}_{t-1} + b^{(\ell)}_r, \qquad
r^{(\ell)}_t = \sigma(s^{r,\ell}_t) \tag{A.1}
$$

$$
s^{z,\ell}_t = W^{(\ell)}_z a^{(\ell)}_t + U^{(\ell)}_z h^{(\ell)}_{t-1} + b^{(\ell)}_z, \qquad
z^{(\ell)}_t = \sigma(s^{z,\ell}_t) \tag{A.2}
$$

$$
s^{n,\ell}_t = W^{(\ell)}_n a^{(\ell)}_t + U^{(\ell)}_n \bigl(r^{(\ell)}_t \odot h^{(\ell)}_{t-1}\bigr) + b^{(\ell)}_n, \qquad
n^{(\ell)}_t = \tanh(s^{n,\ell}_t) \tag{A.3}
$$

$$
h^{(\ell)}_t = \bigl(1 - z^{(\ell)}_t\bigr) \odot n^{(\ell)}_t \;+\; z^{(\ell)}_t \odot h^{(\ell)}_{t-1} \tag{A.4}
$$

Explicit answers to the master §24 checklist:

- **Reset gate convention:** reset is applied to $h_{t-1}$ **before** the recurrent matrix (reset-before / candidate in master §24). Locking this matters because the reset-after convention produces different derivatives through $U_n$.
- **Update gate convention:** $z_t$ multiplies $h_{t-1}$ (keep gate); $1 - z_t$ multiplies the candidate. $z_t = 1$ means full carry.
- **Candidate activation:** $\tanh$.
- **Bias arrangement:** one joint bias per gate (D2). Not per-branch.
- **Matrix orientation:** $W \in \mathbb{R}^{H \times I}$, $U \in \mathbb{R}^{H \times H}$; column-vector math (D3).
- **Input and recurrent dimensions:** layer 1: $I_1 = 65$, $H = 128$. Layer 2: $I_2 = 128$, $H = 128$.
- **Hidden state dimensions:** 128 per layer, both layers.
- **Reset before or after the recurrent matrix:** before (inside the $U_n$ argument).
- **Recurrent biases separate:** no (D2).
- **Exact parameter count:** 231,363 (§A.6, script-verified).

Initial hidden states: $h^{(1)}_{-1} = h^{(2)}_{-1} = 0$ at stream start and at each validation episode (D15, O-5).

### §A.3 Output prediction heads (D5)

| Head | Source state | Prediction | Output dim | Target | Queue |
|---|---|---|---:|---|---|
| V1 | $h^{(1)}_t$ | $p_{1,t} = V_1 h^{(1)}_t + b_{V_1}$ | 65 | $\mathrm{onehot}_{65}(x_{t+1})$ | L1 |
| V14 | $h^{(1)}_t$ | $p_{14,t} = V_{14} h^{(1)}_t + b_{V_{14}}$ | 65 | $\mathrm{onehot}_{65}(x_{t+4})$ | L1 |
| V2 | $h^{(2)}_t$ | $p_{2,t} = V_2 h^{(2)}_t + b_{V_2}$ | 128 | $\mathrm{sg}\bigl[h^{(1)}_{t+1}\bigr]$ | L2 |
| V24 | $h^{(2)}_t$ | $p_{24,t} = V_{24} h^{(2)}_t + b_{V_{24}}$ | 128 | $\mathrm{sg}\bigl[h^{(1)}_{t+4}\bigr]$ | L2 |
| C | $h^{(2)}_t$ | $q_t = \mathrm{softmax}(C h^{(2)}_t + b_C)$ | 65 | $x_{t+1}$ (class ID) | CE |

The 65-wide token heads are retained deliberately: `acc65`, the uniform-65 chance reference, and the head shapes then match Stage 2.5.2 definitions exactly, and the same matrices transfer to NTP (65 classes) and Shakespeare policy A (62 active + headroom) later without reshaping. The cost of the 56 unused rows is negligible.

### §A.4 Complete parameter list

28 tensors. Shapes are `(rows, cols)`.

| Group | Tensors | Shape(s) | Scalars |
|---|---|---|---:|
| Layer 1 | $W^{(1)}_r, W^{(1)}_z, W^{(1)}_n$ | 3 × (128, 65) | 24,960 |
| Layer 1 | $U^{(1)}_r, U^{(1)}_z, U^{(1)}_n$ | 3 × (128, 128) | 49,152 |
| Layer 1 | $b^{(1)}_r, b^{(1)}_z, b^{(1)}_n$ | 3 × (128,) | 384 |
| Layer 2 | $W^{(2)}_r, W^{(2)}_z, W^{(2)}_n$ | 3 × (128, 128) | 49,152 |
| Layer 2 | $U^{(2)}_r, U^{(2)}_z, U^{(2)}_n$ | 3 × (128, 128) | 49,152 |
| Layer 2 | $b^{(2)}_r, b^{(2)}_z, b^{(2)}_n$ | 3 × (128,) | 384 |
| Heads | $V_1, V_{14}$ | 2 × (65, 128) | 16,640 |
| Heads | $b_{V_1}, b_{V_{14}}$ | 2 × (65,) | 130 |
| Heads | $V_2, V_{24}$ | 2 × (128, 128) | 32,768 |
| Heads | $b_{V_2}, b_{V_{24}}$ | 2 × (128,) | 256 |
| Heads | $C$ | (65, 128) | 8,320 |
| Heads | $b_C$ | (65,) | 65 |
| **Total** | **28 tensors** | | **231,363** |

Subtotals: GRU backbone 173,184; heads 58,179.

### §A.5 Parameter count, independently checked

Closed form, joint-bias convention (D2):

$$
N_{\text{GRU}} = 3(HI_1 + H^2 + H) + 3(HI_2 + H^2 + H) = 74{,}496 + 98{,}688 = 173{,}184
$$

$$
N_{\text{heads}} = 3 \cdot (65 \cdot 128 + 65) + 2 \cdot (128 \cdot 128 + 128) = 25{,}155 + 33{,}024 = 58{,}179
$$

$$
N_{\text{total}} = 231{,}363
$$

This matches the master §25 preliminary count. It was verified independently by building the tensor inventory in `scripts/verify_stage26_counts.py` (Appendix B), which asserts each subtotal and the total. **Parameter matching (master §23) applies among the three Stage 2.6 systems, which share this exact architecture and count; the GRU is deliberately not forced to the old tanh architecture's 115,907 parameters, and 231,363 is the reported exact number.** Conditional notes: (i) the count assumes the joint-bias convention — separate input/recurrent biases would add $3H = 384$ per layer and require recounting; (ii) if the reviewer changes the head set, §A.4 must be regenerated and re-verified before implementation.

---

## §B Forward derivation

### §B.1 Layer 1 (per stream position $t$)

Input $a^{(1)}_t = x_t \in \mathbb{R}^{65}$; carry $h^{(1)}_{t-1} \in \mathbb{R}^{128}$.

| Step | Equation | Shapes |
|---|---|---|
| reset preactivation | $s^{r,1}_t = W^{(1)}_r x_t + U^{(1)}_r h^{(1)}_{t-1} + b^{(1)}_r$ | (128,65)(65,) + (128,128)(128,) + (128,) → (128,) |
| reset gate | $r^{(1)}_t = \sigma(s^{r,1}_t)$ | (128,) |
| update preactivation/gate | $s^{z,1}_t = W^{(1)}_z x_t + U^{(1)}_z h^{(1)}_{t-1} + b^{(1)}_z$; $z^{(1)}_t = \sigma(s^{z,1}_t)$ | (128,) |
| candidate preactivation | $s^{n,1}_t = W^{(1)}_n x_t + U^{(1)}_n (r^{(1)}_t \odot h^{(1)}_{t-1}) + b^{(1)}_n$ | (128,) |
| candidate | $n^{(1)}_t = \tanh(s^{n,1}_t)$ | (128,) |
| state update | $h^{(1)}_t = (1 - z^{(1)}_t) \odot n^{(1)}_t + z^{(1)}_t \odot h^{(1)}_{t-1}$ | (128,) |

### §B.2 Layer 2

Input $a^{(2)}_t = h^{(1)}_t \in \mathbb{R}^{128}$; carry $h^{(2)}_{t-1} \in \mathbb{R}^{128}$. Identical cell equations (A.1)–(A.4) with layer-2 parameters. There are no other cross-layer connections: layer 2 sees layer 1 only through $a^{(2)}_t = h^{(1)}_t$ at the same position $t$.

### §B.3 Heads

Computed exactly as in §A.3, at every position (training-time evaluation of the head values is position-independent; the **losses** are masked, §B.4).

### §B.4 Losses and masks on Copy-64 (D5, D6, D7)

Episode structure (unchanged from master §14): content = episode offsets 0–63 (symbols uniform from {0…7}), delimiter = offset 64 (ID 8), answer block = offsets 65–128 (repeats the content). Episodes are concatenated into one continuous token stream.

$$
m_t = \begin{cases} 1 & (t \bmod 129) \ge 65 \\ 0 & \text{otherwise} \end{cases} \tag{B.5}
$$

Per-position losses (all times in the stream; $d \in \{1,4\}$):

$$
L_C(t) = m_t \cdot \bigl(-\log q_t[x_{t+1}]\bigr) \tag{B.6}
$$

$$
L_{V1}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{onehot}_{65}(x_{t+1}) - p_{1,t} \bigr\rVert^2, \qquad
L_{V14}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{onehot}_{65}(x_{t+4}) - p_{14,t} \bigr\rVert^2 \tag{B.7}
$$

$$
L_{V2}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{sg}\bigl[h^{(1)}_{t+1}\bigr] - p_{2,t} \bigr\rVert^2, \qquad
L_{V24}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{sg}\bigl[h^{(1)}_{t+4}\bigr] - p_{24,t} \bigr\rVert^2 \tag{B.8}
$$

$$
L = \sum_t \Bigl[ L_C(t) + \lambda_{\text{aux}} \bigl( L_{V1}(t) + L_{V14}(t) + L_{V2}(t) + L_{V24}(t) \bigr) \Bigr], \qquad \lambda_{\text{aux}} = 1.0 \tag{B.9}
$$

Declared decisions and their consequences:

1. **Targets are stop-gradient constants** (D6). In particular the V2/V24 targets are recorded layer-1 states, detached. No gradient flows through any target. The finite-difference protocol of §F.2 is built to match exactly this convention.
2. **Aux heads use the answer-block mask** (D7). Rationale: during the content block the next content symbol is genuinely random, so unmasked aux losses inject irreducible noise into both BPTT gradients and EGC error statistics; with the answer-block mask, every aux error is memory-attributable, which matches the EGC causal-event philosophy (events should signal memory failures, not coin flips). Consequence: EGC events can only be emitted at answer positions. Open item O-3 (old policy UNVERIFIABLE; default stands as a new declared choice).
3. **Boundary quirk preserved and now precisely indexed (v1.1):** at the last answer position of an episode (offset 128), the targets $x_{t+1}$, $h^{(1)}_{t+1}$ refer to the next episode's first token — genuinely unpredictable, and the scored position at offset 128 has **no corresponding write inside the same episode** (full indexing in §D.7). This is 1 of the 64 scored positions per episode and is part of the frozen task definition; the mask is **not** altered (master §40).
4. The training forward pass is window-local under the §C.5a timeline; the validation protocol uses fresh states per episode (§G.4, O-5).

### §B.5 Tensor inventory per step (shapes)

| Tensor | Shape | Tensor | Shape |
|---|---|---|---|
| $x_t$ | (65,) | $h^{(2)}_{t-1}$ | (128,) |
| $s^{r,1}_t, s^{z,1}_t, s^{n,1}_t$ | (128,) each | $s^{r,2}_t, s^{z,2}_t, s^{n,2}_t$ | (128,) each |
| $r^{(1)}_t, z^{(1)}_t, n^{(1)}_t, h^{(1)}_t$ | (128,) each | $r^{(2)}_t, z^{(2)}_t, n^{(2)}_t, h^{(2)}_t$ | (128,) each |
| $p_{1,t}, p_{14,t}, q_t$ | (65,) each | $p_{2,t}, p_{24,t}$ | (128,) each |

Loss scalars: $L_C, L_{V1}, L_{V14}, L_{V2}, L_{V24} \in \mathbb{R}$.

### §B.6 Aggregation conventions

- The forward pass is **window-local** (§C.5a): each window's forward runs under that window's parameters from the frozen carry-in, and lookahead targets beyond the window's right edge are produced by the declared 4-cell layer-1-only extension under the same parameters (D16). Therefore aux targets at $t+d$ are always available as frozen constants, including across window edges; no loss term is dropped at window edges. (v1.0's "continuous forward pass" phrasing is retired — with per-window parameter updates it was underspecified; the exact timeline is §C.5a.)
- C head softmax is computed at every position; its CE term contributes only where $m_t = 1$. Aux regression values are computed at every position and multiplied by $m_t$ (compute-all, mask-after). This convention is declared so that operation counters are well-defined (§E.3).

---
## §C BPTT derivation

### §C.1 One-step cell Jacobian

From (A.4), $h_t$ depends on $h_{t-1}$ through four paths (direct carry; through $n_t$; through $z_t$; through $r_t$). With $J_t := \dfrac{\partial h_t}{\partial h_{t-1}}$:

$$
\boxed{\;
\begin{aligned}
J_t ={}& \mathrm{diag}(z_t)
+ \mathrm{diag}(1 - z_t)\,\mathrm{diag}(1 - n_t^2)\, U_n\, \mathrm{diag}(r_t) \\
&+ \mathrm{diag}\bigl(z_t (1 - z_t)\bigr)\, \mathrm{diag}(h_{t-1} - n_t)\, U_z \\
&+ \mathrm{diag}(1 - z_t)\,\mathrm{diag}(1 - n_t^2)\, U_n\, \mathrm{diag}(h_{t-1})\, \mathrm{diag}\bigl(r_t (1 - r_t)\bigr)\, U_r
\end{aligned}
\;}
\tag{C.1}
$$

Term-by-term derivation (all per layer; layer indices dropped for readability):

- **Direct:** $h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}$ → $\partial h_t / \partial h_{t-1} \supset \mathrm{diag}(z_t)$.
- **Through $n$:** $s^n_t = \cdots + U_n (r_t \odot h_{t-1})$ → $\partial s^n_t / \partial h_{t-1} = U_n \mathrm{diag}(r_t)$; then $\mathrm{diag}(1 - n_t^2)$ and $\mathrm{diag}(1 - z_t)$.
- **Through $z$:** $s^z_t = \cdots + U_z h_{t-1}$ → $\partial s^z_t / \partial h_{t-1} = U_z$; $\partial z_t / \partial s^z_t = \mathrm{diag}(z_t(1-z_t))$; $\partial h_t / \partial z_t = \mathrm{diag}(h_{t-1} - n_t)$ (from $h_t = n_t + z_t \odot (h_{t-1} - n_t)$).
- **Through $r$:** $s^r_t = \cdots + U_r h_{t-1}$ → $\partial r_t / \partial h_{t-1} = \mathrm{diag}(r_t(1-r_t)) U_r$; $\partial s^n_t / \partial r_t = U_n \mathrm{diag}(h_{t-1})$; then as through $n$.

### §C.2 Adjoint recursion (full cell backward; v1.3.5 — (C.5) n-path term corrected)

Let $g_t := \partial L / \partial h_t$ (total upstream adjoint at position $t$). Define the three gate adjoints:

$$
\bar g^{n}_t = (1 - z_t) \odot (1 - n_t^2) \odot g_t \tag{C.2}
$$

$$
\bar g^{z}_t = (h_{t-1} - n_t) \odot z_t (1 - z_t) \odot g_t \tag{C.3}
$$

$$
\bar g^{r}_t = r_t (1 - r_t) \odot h_{t-1} \odot \bigl( U_n^T \bar g^{n}_t \bigr) \tag{C.4}
$$

Then the carried adjoint and the input adjoint are:

$$
\frac{\partial L}{\partial h_{t-1}} \;{+}{=}\; z_t \odot g_t \;+\; r_t \odot \bigl( U_n^T \bar g^{n}_t \bigr) \;+\; U_z^T \bar g^{z}_t \;+\; U_r^T \bar g^{r}_t \tag{C.5}
$$

$$
\frac{\partial L}{\partial a_t} \;{=}\; W_r^T \bar g^{r}_t + W_z^T \bar g^{z}_t + W_n^T \bar g^{n}_t \tag{C.6}
$$

**v1.3.5 correction of (C.5).** (C.5) must equal $J_t^T g_t$ for the one-step Jacobian (C.1). The n-path term of (C.1) is $\mathrm{diag}(1-z_t)\,\mathrm{diag}(1-n_t^2)\,U_n\,\mathrm{diag}(r_t)$, whose transpose applies $\mathrm{diag}(r_t)$ **after** $U_n^T$: the carried n-path contribution is $r_t \odot (U_n^T \bar g^{n}_t)$, not $U_n^T(r_t \odot \bar g^{n}_t)$ as v1.3.4 printed. The printed form is wrong whenever $U_n$ has off-diagonal mass (the $r$ weighting lands on the wrong side of the matrix product) and was caught by the BPTT-first implementation work unit's §F.2/F4-MW-1 finite-difference checks, which compare gradients against the declared objective and cannot pass with the printed form (numerically confirmed against $(C.1)^T g$ and central finite differences, 2026-11-30). The corrected form shares the single $U_n^T \bar g^{n}$ product between (C.4) and the (C.5) carry term, so a per-layer-step backward costs $3H^2$ `mm_mac`, not $4H^2$ — §D.3, §D.6, §E.3, §F.8 and Appendix B carry the corrected counts (every changed number recomputed and re-asserted; verifier re-run, `ALL ASSERTIONS PASSED`). (C.1), (C.6) and (C.7)–(C.9) are unchanged; all elementwise (`ew_mul`/`ew_add`) counts are unchanged — the corrected form spends its one $r \odot (U_n^T \bar g^{n})$ product where the uncorrected form spent $r \odot \bar g^{n}$.

Parameter gradients per step (accumulated over the window):

$$
\nabla_{W_n} \;{+}{=}\; \bar g^{n}_t a_t^T, \quad
\nabla_{U_n} \;{+}{=}\; \bar g^{n}_t \bigl(r_t \odot h_{t-1}\bigr)^T, \quad
\nabla_{b_n} \;{+}{=}\; \bar g^{n}_t \tag{C.7}
$$

$$
\nabla_{W_z} \;{+}{=}\; \bar g^{z}_t a_t^T, \quad
\nabla_{U_z} \;{+}{=}\; \bar g^{z}_t h_{t-1}^T, \quad
\nabla_{b_z} \;{+}{=}\; \bar g^{z}_t \tag{C.8}
$$

$$
\nabla_{W_r} \;{+}{=}\; \bar g^{r}_t a_t^T, \quad
\nabla_{U_r} \;{+}{=}\; \bar g^{r}_t h_{t-1}^T, \quad
\nabla_{b_r} \;{+}{=}\; \bar g^{r}_t \tag{C.9}
$$

Sign-consistency spot check for (C.3): if $h_{t-1,i} > n_{t,i}$, increasing $z_{t,i}$ pulls $h_{t,i}$ toward the carried value, so $\partial h_{t,i} / \partial z_{t,i} > 0$; (C.3) has exactly this sign.

### §C.3 Head gradients

Classifier (CE, masked):

$$
\frac{\partial L_C(t)}{\partial (C h^{(2)}_t + b_C)} = m_t \bigl( q_t - \mathrm{onehot}_{65}(x_{t+1}) \bigr) \equiv \delta^C_t
$$

$$
\nabla_C \;{+}{=}\; \delta^C_t \bigl(h^{(2)}_t\bigr)^T, \qquad
\nabla_{b_C} \;{+}{=}\; \delta^C_t, \qquad
g^{(2),C}_t = C^T \delta^C_t
$$

Regression heads (masked squared error, residual $\rho_{c,t} := p_{c,t} - y_{c,t}$):

$$
\nabla_{V_c} \;{+}{=}\; m_t \, \rho_{c,t}\, \bigl(\text{source}_c\bigr)^T, \qquad
\nabla_{b_{V_c}} \;{+}{=}\; m_t \, \rho_{c,t}, \qquad
g^{\text{head}}_{c,t} = V_c^T \bigl( m_t \rho_{c,t} \bigr)
$$

where $\text{source}_c = h^{(1)}_t$ for $c \in \{1, 14\}$ (delta enters $g^{(1)}_t$) and $h^{(2)}_t$ for $c \in \{2, 24\}$ (delta enters $g^{(2)}_t$). Targets are constants (D6), so no gradient flows into any target position.

### §C.4 Two-layer backward ordering and cross-layer propagation

Within a window, process positions in **descending** order $\tau = T_{\text{end}} \to T_{\text{start}}$; maintain running adjoints $g^{(1)}, g^{(2)}$ (vectors) and gradient accumulators:

1. **Seed step (at position $\tau$):** add head deltas: $g^{(1)}_\tau \mathrel{+}= g^{\text{head}}_{1,\tau} + g^{\text{head}}_{14,\tau}$; $g^{(2)}_\tau \mathrel{+}= g^{(2),C}_\tau + g^{\text{head}}_{2,\tau} + g^{\text{head}}_{24,\tau}$.
2. **Layer-2 cell backward at $\tau$:** apply (C.2)–(C.9) with $g_\tau = g^{(2)}_\tau$, $a_\tau = h^{(1)}_\tau$; this produces the layer-2 parameter gradients, the carried adjoint increment into $g^{(2)}_{\tau-1}$, and the input adjoint $\partial L / \partial a^{(2)}_\tau$ from (C.6). Cross-layer propagation is: $g^{(1)}_\tau \mathrel{+}= \partial L / \partial a^{(2)}_\tau$.
3. **Layer-1 cell backward at $\tau$:** apply (C.2)–(C.9) with $g_\tau = g^{(1)}_\tau$, $a_\tau = x_\tau$; this produces layer-1 parameter gradients and the carried adjoint increment into $g^{(1)}_{\tau-1}$. The (C.6) output for layer 1 would differentiate with respect to the data $x_\tau$; **it is not computed at all (v1.3.1)**: $x$ is fixed stream data and a leaf of the declared window objective, so that gradient has no consumer — the three $W^{(1)T}$ matvecs and their $2H$ pairwise sums are skipped (v1.3 counted them although the result was discarded; §E.3 corrects the totals). Layer 2 is untouched: its (C.6) output is the cross-layer seed $g^{(1)}_\tau \mathrel{+}= \partial L / \partial a^{(2)}_\tau$ and is required.

At $\tau = T_{\text{start}}$, the increments into $g^{(1)}_{T_{\text{start}}-1}$ and $g^{(2)}_{T_{\text{start}}-1}$ are computed and **discarded** — they are the intentionally truncated boundary terms (§C.5). Ordering note: step 3 at position $\tau$ must run after step 2 at position $\tau$ (so that the cross-layer seed is included) and after step 3 at $\tau + 1$ (which produced part of $g^{(1)}_\tau$); the descending loop guarantees both.

### §C.5 TBPTT boundary policy (D8) — declared objective and exactness scope

> **Declared BPTT objective (per window $W = [s, s + T_w)$, $T_w = 256$).**
> $L_W(\theta\,;\,c) = \sum_{t \in W} \bigl[ L_C(t) + \lambda_{\text{aux}} \sum_c L_{c}(t) \bigr]$ with
> (i) the carry-in states $h^{(1)}_{s-1}, h^{(2)}_{s-1}$ **frozen leaf constants** — their values are the end states of the previous window's forward pass, produced under the parameters in effect during that forward (§C.5a);
> (ii) all auxiliary targets frozen constants, including the lookahead targets provided by the window's own extension (D16);
> (iii) inputs $x_t$ treated as data.
> The training procedure applies **one optimizer step per window** on $\nabla_\theta L_W$ computed by §C.2–§C.4, on the exact timeline of §C.5a.

Point-by-point answers to master §27:

- **What is frozen at a boundary:** the carry-in states of both layers and all aux targets (including the lookahead targets crossing the right edge).
- **Which hidden states become leaf constants:** $h^{(1)}_{s-1}$, $h^{(2)}_{s-1}$.
- **Which activations are stored:** only the current window's own forward values (plus its 4-cell extension, transiently). There is no cross-window activation reuse. Emission-time snapshots are an EGC mechanism (§D.5–§D.6), not a BPTT mechanism, in this spec.
- **Which target-side gradients propagate in the current window:** the full within-window graph, including the layer-2-to-layer-1 input path (C.6) — the GRU analogue of the Stage 2.5.2 "L2 target-side gradients into the current target-window activation" fix. All targets are inside the declared objective as constants.
- **Which temporal derivatives are intentionally truncated:** exactly the increments into $g^{(1)}_{s-1}$ and $g^{(2)}_{s-1}$ (the cross-boundary carry terms) and everything upstream of them.
- **Which snapshots are required:** none for BPTT itself.
- **Whether Adam may update parameters between emission and target arrival:** for BPTT, Adam updates exactly once per window — after that window's backward and before the next window's forward (§C.5a); the next window uses the updated parameters with the carry recorded before the update. For EGC this question is answered in §D.9 (updates happen at application time; VP stays exact for its declared surrogate).
- **Exactness scope:** the window gradient is **exact** for the declared window objective above. It is **not** full BPTT over the untruncated stream, and no such claim is made anywhere.

**Relation to Stage 2.5.2 (O-8) — marked UNVERIFIABLE, explicitly (review correction 4).** The Stage 2.5.2 memo's declared objective included carry-gradient terms computed with emission-time snapshots (master §16 summary). The original equations and source are unavailable; the Stage 2.5.2 bundle is not in the historical archive, and recovery was abandoned by owner decision (2026-11-30, §0.4). Therefore:

> **UNVERIFIABLE:** the claim that frozen-leaf TBPTT is equivalent to, or continuous with, the Stage 2.5.2 carry-correction objective **cannot be established from any available artifact**. No equivalence or continuity is claimed, implied, or assumed anywhere in this specification.

Consequence and status: frozen-leaf TBPTT is adopted as a **new, explicitly declared objective**, not a continuation of the old one. Per the review (correction 4), either a GRU-specific carry-correction derivation with tests, or explicit identification of frozen-leaf as a changed objective requiring project-owner approval, must precede implementation. This revision takes the second path and records the approval requirement as §G.5 precondition 2. (The v1.0 remark that the frozen-leaf convention eliminates the old memo's sign-flip defect class is retained strictly as a property of the new objective — it is not a statement about the old objective.)

Boundary alignment detail (D8): windows tile the stream at offsets that are multiples of $T_w$; a final partial window at the budget end is trained on its actual length so that exactly 120,000 tokens are streamed. No episode-aligned special casing (O-4). The exact per-window order of operations is §C.5a.

### §C.5a Exact window/update timeline (D8, D16; review correction 5)

For window $j$ with span $W_j = [s_j,\, s_j + T_w)$, $s_j = j\,T_w$ (the final partial window trains on its actual length), let $\theta_j$ denote the parameter vector after window $j{-}1$'s Adam step ($\theta_0$ = initialization). The six review-demanded answers are embedded in the steps and tabulated below.

1. **Carry-in (frozen leaf).** $c_j = \bigl(h^{(1)}_{s_j-1}, h^{(2)}_{s_j-1}\bigr)$ = the end states of window $j{-}1$'s forward pass, produced under $\theta_{j-1}$ and **not** modified by the intervening Adam update. For $j = 0$: zero states. These are leaves of window $j$'s gradient graph; no gradient flows into them.
2. **Forward pass (parameters $\theta_j$).** Run cells over $t \in W_j$ from $c_j$ under $\theta_j$; store per-step activations (§B.5). Head values are computed at every position; losses follow the compute-all-mask-after convention (§B.6). The window gradient is evaluated at this same parameter point $\theta_j$.
3. **Lookahead-target extension (D16).** Continue the **layer-1-only** forward for $d_{\max} = 4$ further positions ($s_j + T_w \dots s_j + T_w + 3$) under the same $\theta_j$, from the window's end layer-1 state. These cells seed no loss; they exist solely to supply the frozen V2/V24 targets $h^{(1)}_{t+d}$ for the window's right-edge positions ($t + d \le s_j + T_w + 3$ covers every $t \in W_j$ and every $d \in \{1, 4\}$). Token targets $x_{t+1}, x_{t+4}$ are stream data and need no forward. The extension's cell applications are then **discarded**; the next window re-processes those positions under its own parameters. No loss term is dropped at any window edge.
4. **Backward.** §C.2–§C.4 on the stored window activations, with $c_j$ and all targets (including the extension-provided ones) frozen. Output: $\nabla_\theta L_{W_j}$, exact for the declared objective of §C.5.
5. **Adam step.** $\theta_{j+1} = \mathrm{Adam}(\theta_j, \nabla_\theta L_{W_j})$, applied after step 4 and **before** window $j{+}1$'s forward. Exactly one optimizer step per window; no other parameter changes occur.
6. **Carry-out.** $c_{j+1} = \bigl(h^{(1)}_{s_j + T_w - 1},\, h^{(2)}_{s_j + T_w - 1}\bigr)$ — the states produced by window $j$'s forward under $\theta_j$. The Adam update does not retroactively change them. The states therefore lag the parameters by one update at each boundary; this is declared frozen-leaf streaming semantics, not an oversight.

| Review question | Answer |
|---|---|
| Carry-in source | Previous window's forward end-states under that window's parameters; zeros at stream start (step 1). |
| Parameter version used for forward and gradient | $\theta_j$, i.e., the post-previous-update parameters; forward and backward are evaluated at the same point (steps 2 and 4). |
| Lookahead targets crossing window boundaries | Supplied by the 4-cell layer-1-only extension under $\theta_j$; extension applications discarded and re-processed by the next window (step 3, D16). |
| When targets are computed relative to Adam | All of window $j$'s targets are computed during steps 2–3, **before** window $j$'s Adam step (step 5); they are frozen thereafter and never recomputed for window $j$'s gradient. |
| State carried into the next window after the update | Window $j$'s own forward end-states, produced under $\theta_j$ before the update; not recomputed after it (step 6). |
| Values frozen for the window gradient | Carry-in $c_j$; all targets (including lookahead); stream tokens. Everything else is differentiated. |

Stream accounting: the training stream materializes budget + 4 = **120,004** tokens; exactly **120,000** are trained (the final window's extension consumes the last 4 tokens as target-only tokens; no trained cell application uses them). The extension adds $4 \times 469 = 1{,}876$ layer-1-only forward cells per 120k run — 0.174% of the run's MAC-equivalents (§E.3; v1.3.5, against the corrected run total) — and is declared, counted overhead (run JSON).

### §C.6 Two-window finite-difference validation protocol

Purpose: validate the implementation's window gradients against the **declared** objective, and quantify (not hide) the truncated cross-boundary term.

Setup: fixed short test stream; windows $A = [0, T_w)$, $B = [T_w, 2T_w)$; $T_w$ small (e.g., 8) for FD precision.

1. Run window $A$'s forward at current $\theta$ **including its 4-cell extension** (§C.5a); record the boundary carry $c^\ast = (h^{(1)}_{T_w - 1}, h^{(2)}_{T_w - 1})$ and **all** aux targets, including the extension-provided lookahead targets.
2. Define $F(\theta') = L_A(\theta'\,;\,0) + L_B(\theta'\,;\,c^\ast)$ — carry, extension targets, and all other targets frozen at the recorded values; activations otherwise recomputed under $\theta'$ by an **independently written forward** (not the implementation's backward code path).
3. Check: $\hat g_A + \hat g_B$ (implementation) vs central finite differences of $F$ — per-parameter-group, sampled entries (§F.2 for sampling and tolerances).
4. Truncation diagnostic (reported, not pass/fail): FD of the *true chained* objective $L_A(\theta'; 0) + L_B(\theta'; c(\theta'))$ where the carry **and the lookahead targets** are recomputed under each perturbed $\theta'$; the difference from step 3 quantifies exactly the omitted cross-boundary sensitivity.

The old Stage 2.5.2 memo's two-window test (48 checks, worst rel. err. $1.09 \times 10^{-7}$) validated its own declared objective; the GRU stage must re-derive and re-run its own version above — it is not inherited evidence.

---

## §D EGC derivation for the GRU

### §D.1 Channels and delayed errors

The five readouts map to three queues exactly as in Stage 2.5.2: {V1, V14} → L1, {V2, V24} → L2, {C} → CE.

**Delayed error definition.** A prediction made at position $t$ with horizon $d \in \{1, 4\}$ can only be scored at $t + d$ (CE: $d = 1$; V1/V2: $d = 1$; V14/V24: $d = 4$). The **error becomes available** at $t_{\text{err}} = t + d$:

$$
e_{V1}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{onehot}_{65}(x_{t+1}) - p_{1,t} \bigr\rVert^2, \qquad
e_{V14}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{onehot}_{65}(x_{t+4}) - p_{14,t} \bigr\rVert^2
$$

$$
e_{V2}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{sg}\bigl[h^{(1)}_{t+1}\bigr] - p_{2,t} \bigr\rVert^2, \qquad
e_{V24}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{sg}\bigl[h^{(1)}_{t+4}\bigr] - p_{24,t} \bigr\rVert^2
$$

$$
e_C(t) = m_t \cdot \bigl( -\log q_t[x_{t+1}] \bigr)
$$

Because $m_t = 0$ outside the answer block (D7), masked positions produce $e = 0$ and can never exceed any threshold: **events exist only at the 64 answer positions per episode**. The event record is created at $t_{\text{err}}$, when the error value is known, and — v1.3 — the **complete 28-tensor parameter vector is snapshotted at that moment** (the VP evaluation point; §D.2a); the differentiated object is the declared span surrogate of §D.2, computed from the event's frozen record. Of the 64 scored positions, the offset-128 position has a cross-episode target (§B.4.3, §D.7): its event is mechanically valid — the error is computable — and its chain trains generic state maintenance and the readout, but **no same-episode write exists for its target**, so no chain length can attribute it to a storage write.

**Emission rule (declared defaults; old machinery UNVERIFIABLE, O-1).** Per channel $c$, maintain a fixed-size error histogram and an adaptive threshold $\tau_c$ (§D.8). When $e_c(t) > \tau_c$ and the queue is below its pending cap, an event is emitted with deadline delay $\Delta \sim \text{Uniform}\{1,\dots,16\}$; application is due at $t_{\text{app}} = t_{\text{err}} + \Delta$ (D10, O-1). Events whose chain span would predate the stream start are still emitted; their chain floor is clamped at position 0 with $h_{-1} = 0$ as a frozen leaf.

### §D.2 Declared EGC local objective (v1.3 — one scalar, two evaluation points; mechanism corrected)

**Data classes.** For an event with prediction position $t$, channel $c$, and chain length $K$, three classes of quantities are distinguished. This resolves the v1.0 contradiction between "every activation is frozen" and differentiating through the chain.

1. **Frozen record $\mathcal{A}^\ast$ — constants of the objective:** the span token IDs $x_{t-K+1..t}$; the chain-floor states $h^{(1)}_{t-K}$ (and $h^{(2)}_{t-K}$ for L2/CE events), recorded frozen leaves — their own provenance (they were produced by the online forward under the parameters live at $t-K$) is irrelevant to exactness because they are leaves: held constant, never differentiated through; the channel target $y_c$ (token IDs for V1/V14/C; the recorded detached 128-vectors for V2/V24); the mask value $m_t$.
2. **Differentiated variables:** all 28 parameter tensors, evaluated at the variant's **evaluation point** (below; §D.2a for the VP mechanism).
3. **Recorded cache values — online forward activations:** the per-step ring's $r, z, n, h_{\tau-1}$ and head outputs over the span. They are (i) the trigger evidence (the emission-time error that fired the event), and (ii) verification references (the conditional no-drift bit-identity diagnostic, §D.2a, §F.3). Under parameter drift they are **not** the evaluation of the span surrogate at any single parameter vector (Proposition 1, §D.2a); they are therefore **not** coefficient sources for the gradient computation, except under the certified no-drift condition (§D.2a). (v1.2 listed them as the coefficient source of VP's fast path unconditionally — retracted there.)

**Scalar surrogate — one function, two evaluation points.** The surrogate is unchanged from v1.1/v1.2 as a *function*:

$$
e^{\text{surr}}_c(\theta\,;\,\mathcal{A}^\ast) \;=\; \text{the channel-}c\text{ loss obtained by running the declared cell equations (A.1)–(A.4) and the channel head from the frozen floor over the frozen span under } \theta .
$$

- **EGC-VP** applies $G = \nabla_\theta e^{\text{surr}}_c$ evaluated at the **emission-snapshot parameter vector** $\theta^{(e)}$ — the complete 28-tensor vector snapshotted at event creation ($t_{\text{err}}$). It is computed by the **canonical span recompute** from the frozen floor under $\theta^{(e)}$ (§D.3). This is exact **by construction**: the recompute *is* the declared objective's evaluation at that point, so its adjoint recursion (C.2)–(C.9) is the exact gradient there — no property of the recorded cache is assumed. A recorded-activation fast path exists **only** under the certified no-drift condition, in which case it is bit-identical to the recompute (Proposition 2, §D.2a); without the certificate it is prohibited (it is the v1.0-class hybrid — recorded activations that the snapshot's matrices did not produce).
- **EGC-A** applies $G = \nabla_\theta e^{\text{surr}}_c$ evaluated at the **application-time parameter vector** $\theta_{\text{app}}$ (the live vector when the event is applied), computing the chain on a **full recompute of the span under current weights** from the frozen floor (§D.3, §D.6). This is the review-sanctioned "current-weight scalar objective" option. The v1.0 hybrid — recorded activations combined with current matrices — is **retracted and prohibited**: it is not the gradient of any declared scalar (negative control, §F.3).
- The surrogate **value** at a variant's evaluation point equals the recorded emission-time error **whenever the no-drift condition holds** (the same condition as the fast-path certificate, §D.2a) — the guarantee is one-directional (v1.3.1: the v1.3 "iff" is corrected). The converse does **not** hold: under drift the recomputed value is in general different from the recorded error, but the two **scores can also match accidentally** — the update can leave this span's scalar value unchanged, or produce a coincidentally equal one. Matching scores are therefore **not evidence** of no drift, and no value comparison is ever the drift gate — the gate is the machine-checkable counter certificate, which is exact in the counter domain (§D.2a, §D.10a); under drift the recorded error remains trigger evidence only — for **both** variants. (v1.2 asserted the value identity for VP unconditionally; retracted. v1.3 stated the identity as an iff — over-strong in the converse direction; corrected in v1.3.1.)
- **Exactness scope (v1.3 — corrected).** Each variant is the exact gradient of the *same declared scalar* at its own evaluation point: $G_{\text{VP}} = \nabla_\theta e^{\text{surr}}_c(\theta^{(e)};\,\mathcal{A}^\ast)$ and $G_{\text{A}} = \nabla_\theta e^{\text{surr}}_c(\theta_{\text{app}};\,\mathcal{A}^\ast)$. **Neither is the gradient of the global training objective, and neither is presented as full BPTT.** The two applied gradients are gradients of one function at two parameter vectors; their difference is **not** "the weight drift" — the drift is a parameter-space displacement, not a gradient. Because $e^{\text{surr}}_c$ is a composition of affine maps with $\sigma$, $\tanh$, softmax, the squared error, and the log, the exact relationship is the integral form

$$
G_{\text{VP}} - G_{\text{A}} \;=\; \int_0^1 \nabla^2_\theta e^{\text{surr}}_c\bigl(\theta_{\text{app}} + s\,(\theta^{(e)} - \theta_{\text{app}})\bigr)\bigl(\theta^{(e)} - \theta_{\text{app}}\bigr)\,\mathrm{d}s \tag{D.2}
$$

the segment-integrated Hessian applied to the displacement — first order: $G_{\text{VP}} - G_{\text{A}} \approx \nabla^2_\theta e^{\text{surr}}_c(\theta^{(e)})(\theta^{(e)} - \theta_{\text{app}})$. The two directions of implication must not be conflated (v1.3.1 corrects v1.3's "vanishes iff" phrasing; the equation stands unchanged): **(i)** a zero displacement implies a zero difference — if **no** parameter update occurred between creation and application ($\theta_{\text{app}} = \theta^{(e)}$), the two gradients coincide **bit-identically** (same function, same point; testable, §F.3); **(ii)** a zero difference does **not** imply a zero displacement — **the difference between two learning directions can be zero even when the model's parameters changed**: the integral (D.2) vanishes with $\theta^{(e)} \ne \theta_{\text{app}}$ when the surrogate is flat along the segment in the displacement direction (the integrand vanishes identically), and it can also vanish by cancellation (the integrand changes sign along the segment and integrates to zero). An observed zero runtime difference between $G_{\text{VP}}$ and $G_{\text{A}}$ under drift is therefore possible: it is recorded as such (§F.3 S4), is not by itself a test failure, and is **never evidence that the parameters did not change** — drift detection belongs to the counter certificate (§D.2a, §D.10a), not to any gradient-difference or value comparison. Under parameter drift a nonzero difference is **generally expected** when the displacement is nonzero, but it is **not guaranteed** (v1.3.2 replaces v1.3.1's "probability 1 under any continuous distribution of updates" quantifier: no distribution over updates is declared, so an almost-sure claim would be untestable): this expectation is all that S4 asserts, and the binding exactness assertions remain the two finite-difference checks and the machine-checkable update-counter certificate (§D.2a, §D.10a) — a zero difference under drift is recorded as such (§F.3 S4) and is never evidence of no drift. The *applied updates* differ further through the Adam map (D18) and the sparse parameter sets (D17); no closed form for the applied-update difference is asserted. (v1.2's statement that the gradient difference "is exactly the weight drift between emission and application" was mathematically incorrect — a displacement is not a gradient — and is retracted; this implements review item 4 and its v1.3.1 vanishing-case correction.)

### §D.2a Exactness resolution — parameter drift and the selected design (v1.3)

**Event timeline (explicit; review item 1).** Four distinct times govern every event, and they must not be conflated:

| Time | Definition | What happens there |
|---|---|---|
| Prediction time | $t$ | The span's last position; its online forward ran under the vector live at that processing step, $\theta_{(t)}$; the ring's recorded head output is produced under $\theta_{(t)}$. |
| Error availability | $t_{\text{err}} = t + d$ | The target exists in the stream ($x_{t+d}$, or $h^{(1)}_{t+d}$ recorded); the channel error $e_c(t)$ becomes computable from the recorded head output. |
| Event creation and snapshot acquisition | $= t_{\text{err}}$ | The event record is created and the **complete 28-tensor vector then live is frozen** as $\theta^{(e)}$ (the VP evaluation point, §D.6). v1.3.1: "then live" is defined by the per-step order of §D.10a — the snapshot is acquired **after the update phase of step $t_{\text{err}}$ itself**, so it includes every update applied at $t_{\text{err}}$, and the creation counter is the post-update-phase value. |
| Application time | $t_{\text{app}} = t_{\text{err}} + \Delta$ | The chain gradient is computed and the Adam step (D17) is applied. |

Parameters change at every applied update — window steps in the BPTT system, other events' application-time Adam steps in the EGC systems (D17; caps 32/32/32, $\Delta \le 16$) — so nothing in the declared machinery prevents updates **inside the $K$-step historical span** (between the processing steps of $t-K+1$ and $t$) or **between prediction and error availability** (between $t$ and $t_{\text{err}}$). Both are the review's drift cases, and both invalidate the v1.2 reasoning, which examined neither.

**Why the v1.2 exactness claim fails (derived, not assumed).** Write $\theta_{(\tau)}$ for the parameter vector in effect when the online forward processed position $\tau$. The recorded cache satisfies, step by step, $h^{\text{rec}}_\tau = F\bigl(h^{\text{rec}}_{\tau-1}, x_\tau; \theta_{(\tau)}\bigr)$ — the declared cell equations (A.1)–(A.4) at step $\tau$ under the then-live vector — with $h^{\text{rec}}_{t-K}$ the recorded floor. The declared surrogate evaluates the *same recursion* under **one** vector $\theta$ from the frozen floor. Hence:

> **Proposition 1 (cache provenance).** If no parameter update occurred between the processing of the span's first position and the snapshot acquisition at $t_{\text{err}}$ (the **no-drift condition** of the event), the recomputation of the span from the frozen floor under $\theta^{(e)}$ reproduces the recorded cache **bit-identically**, step by step — by determinism of (A.1)–(A.4) and of the head maps under identical inputs, states, and parameter values. Conversely, if an update did occur in that interval, the cache and the recompute are **generally expected** to differ from the first span step whose forward ran under the changed vector — expected, but not guaranteed (v1.3.2 withdraws v1.3.1's "probability 1 under any continuous distribution on the update" quantifier, since no distribution over updates is declared; accidental coincidence at the changed steps cannot be excluded) — which is precisely why the gate is the *machine-checkable certificate* below, never a numerical comparison.

The event's snapshot is acquired at $t_{\text{err}}$, so Proposition 1's hypothesis is exactly "no update in $[\,\text{process}(t-K+1),\, t_{\text{err}}\,)$". The declared machinery (D10) does not enforce it: any *other* event's application inside that interval breaks it, at either drift location the review names. Therefore v1.2's claim — "at $\theta = \theta_{\text{emission}}$ the recomputed activations coincide with the recorded cache bit-identically" — is **false in general**: it mistook Proposition 1's conditional for an identity. Under drift, v1.2's fast path (recorded activations + emission-pinned matrices) mixes activations produced by at least two parameter vectors with matrices that produced none of them; by Proposition 1 it is not the chain of the declared surrogate at any point — an instance of the prohibited v1.0-class hybrid, relocated to the emission point.

> **Proposition 2 (certified fast path).** If the no-drift condition holds, the recorded-activation fast path with the snapshot's chain-read store values (the 14 stores of §D.6, whose creation-time generations are exactly the span-generating ones) produces, **bit-identically**, the canonical recompute's activations and gradient — hence is the exact $\nabla_\theta e^{\text{surr}}_c(\theta^{(e)};\,\mathcal{A}^\ast)$. This is Proposition 1 (cache = recompute) plus the fact that the backward recursion (C.2)–(C.9) applied to identical activations with identical matrix values is bit-identical. If the condition fails, the fast path is prohibited and the canonical recompute is mandatory.

**On the 14-store pinning and the non-versioned $W^{(1)}$/biases (the review's question, answered).** Versioning only the 14 chain-read stores was *arithmetically* sufficient for the fast path's chain arithmetic — the adjoint recursion (C.2)–(C.6) and the gradient assemblies (C.7)–(C.9) never *read* $W^{(1)}$ or any bias: $\nabla_{b} = \sum_\tau \bar g^{(\cdot)}_\tau$ and $\nabla_{W^{(1)}} = \sum_\tau \bar g^{(\cdot)}_\tau\, x_\tau^T$ are carried entirely by the adjoints and the data. But it was *semantically* insufficient for the declared exact scalar objective, in two independent ways: (i) the no-drift condition quantifies over the **whole 28-tensor vector** — an update to $W^{(1)}$ or a bias between span steps breaks the cache identity exactly like an update to a pinned store (Proposition 1), so a 14-store certificate could not even *detect* all violating drifts; (ii) the declared evaluation point is the complete parameter vector, and verifying the gradient claim by finite differences around it (§F.3) requires the emission-time values of all 28 tensors — values that non-versioned tensors do not retain. Both defects are repaired by the full snapshot (§D.6).

**Design comparison (review item 2).**

- **Option A — single-parameter objective, full snapshot, span recompute (SELECTED).** Snapshot the complete 28-tensor vector at a clearly defined evaluation time (here: event creation, $t_{\text{err}}$) and recompute the entire span from the frozen floor under that snapshot. The surrogate remains the unchanged single-parameter scalar of §D.2; the gradient at $\theta^{(e)}$ is exact *by construction* (the recompute *is* the objective's evaluation); drift before or after creation is irrelevant to correctness (the snapshot is immutable); the recorded cache is demoted to trigger evidence and verification reference; the fast path survives as a *certified* bit-identical shortcut (Proposition 2). Costs: one full-vector snapshot per distinct creation-time generation (§E.2a: cap-based worst case 177,686,784 B = 169.46 MiB) and recompute-per-drifted-event (§E.3: the per-event compute ceiling equals EGC-A's).
- **Option B — time-indexed historical-parameter objective (derived, rejected).** Define $e^{\text{traj}}(\theta_{t-K+1},\dots,\theta_t)$ as the channel loss of the span forward that applies step $\tau$ under the version live at $\tau$ — the objective the cache *is* a faithful evaluation of. Its partial gradients are well defined and computable: run the adjoint recursion (C.2)–(C.9) over the cache with each step's Jacobians evaluated at that step's versions (requiring per-(event, step, tensor) generation pins). Stated honestly, as the review demands: this is **not a gradient with respect to one shared parameter vector** — it is a function of $K$ separate parameter vectors; its per-step partials live at $K$ different parameter points, and aggregating them (e.g., summing) into the single applied Adam step is an explicitly *defined update rule* ("apply the sum of the per-step partials evaluated at the historical versions"), not the gradient of any scalar with respect to the vector being updated — D18's per-tensor bias-correction counter and moment semantics would need a new declaration of what "the" gradient sample even is. Its memory bound is also structurally worse: retention depends on the *update density within the window*, not on the pending caps (ESTIMATE: up to $\sim(K + d_{\max} + \Delta_{\max}) = 116$ generations per tensor under per-step updates ≈ 205 MiB at $K = 96$, with per-step handle bookkeeping). Rejected: it forfeits the single-scalar-gradient property that the EGC design, the §D.4/D17 routing, and the entire review history are built on, for no compensating simplification.
- **Option C — restricted update timing (derived, rejected).** Permit an update at a processing step $s$ only if no pending event $e$ has $s \in [t^e - K + 1,\, t^e + d^e)$; then every pending event's span genuinely ran under one unchanged vector (the live one), the cache identity holds *unconditionally* (Proposition 1's hypothesis made a scheduling invariant), and the v1.2-style fast path would be exact with only the 14 chain-read generations pinned. The condition is provable — and computationally self-defeating: each emitted event suppresses updates for $K + d - 1 \ge 65$ steps; any two predictions spaced $\le 64$ positions have overlapping protected windows ($t' - t \le K + d - 2$); answer blocks place a scored prediction at *every* position (and EGC exists for exactly that regime), so the protected windows chain-cover the stream after a bounded warm-up and the achievable update rate is ≈ 0 (even isolated emissions cost one update per $\ge 65$-step window — a ≥ 65× reduction against per-event application, worsening with emission density). Verifiability would *additionally* force the full snapshot anyway: the §F.3 finite-difference reference needs all 28 emission-time values, and C permits updates in $[t_{\text{err}}, t_{\text{app}})$ that destroy them. Rejected: it preserves the fast path by starving the learner.

**Selection rationale.** Option A is the only alternative that keeps every locked property at once: the unchanged §D.2 scalar, exactness *by construction* rather than by a provenance assumption, unchanged benchmark/objective/seeds/budget, unchanged §D.4 routing, D17 sparse sets, and OC-8 counts, and a machine-checkable (not assumed) fast-path condition. Its costs — the snapshot memory of §E.2a and per-event recompute under drift — are bounded, reported, and touch no locked item. This implements the review's instruction not to preserve the old exactness claim merely to avoid changing the design: the *claim* is retracted and the *mechanism* changes; only the objective survives, which is what Option A is for.

**Certificate mechanics (machine-checkable, exact).** The ring gains a per-slot 64-bit **update-counter sidecar** (§D.5): the global parameter-update counter (incremented once per applied Adam step, in any system) is written into each slot when the forward writes it, and the event record stores the counter at creation. At application, the certificate asserts: sidecar values of slots $t-K+1 \dots t$ all equal **and** equal to the creation counter. The counter is non-decreasing, so endpoint equality is equivalent to all-equality; an update in the update phase of any processing step from the floor's processing through $t_{\text{err}}$ — inclusive of $t_{\text{err}}$ itself, whose update phase precedes feedback within the step (§D.10a) — necessarily increments some compared value; this covers an update due exactly when feedback arrives (tested, §F.3 S6). Hence the certificate **passes exactly when the no-drift condition holds** — exact in the counter domain (matching scores under drift remain possible by coincidence and are never used as a gate, §D.2) — at both drift locations the review names (inside the span; between $t$ and $t_{\text{err}}$). A failed certificate forces the canonical recompute and is counted (`span_drift`, run JSON); a passed certificate permits the fast path, whose bit-identity to the recompute is asserted by the §F.3 diagnostic. The certificate is a *derived* equivalence (Proposition 2), not an assumption: the §F.3 drift counterexample suite must fail on any implementation that applies the cached fast path without it.

### §D.3 $K$-step chain backward for the GRU (v1.1; v1.3.1 — the layer-1 chain step skips the input adjoint; v1.3.5 — chain-step mm count $3H^2$)

The chain backward is truncated BPTT of depth $K$ applied to the single channel error term. **Canonical form (defines the objective; v1.3):** recompute the span from the frozen floor under the evaluation-point parameters (VP: the creation-time snapshot $\theta^{(e)}$; A: the live application-time vector), then apply (C.2)–(C.9) over the recomputed span. This canonical form is the exact gradient evaluation for **both** variants — for VP by construction (the recompute is the declared objective's evaluation at $\theta^{(e)}$; §D.2a), for A by definition of its evaluation point. **VP certified fast path (conditional; v1.3):** apply (C.2)–(C.9) directly on the recorded cache values with the snapshot's chain-read store values — permitted **only** when the no-drift certificate passes (§D.2a, §D.5), in which case it is bit-identical to the canonical form (Proposition 2); a failed certificate forces the recompute and is counted. **EGC-A has no fast path:** the recorded activations are stale under current weights, so A always recomputes; using recorded activations with matrices that did not produce them is the prohibited pseudo-gradient (§F.3 negative controls — the application-point hybrid and, new in v1.3, the uncertified cached fast path under drift).

For an L2 or CE event (source state $h^{(2)}_t$):

$$
g^{(2)}_t = V_c^T \rho_{c,t} \quad (\text{L2}) \qquad \text{or} \qquad g^{(2)}_t = C^T \delta^C_t \quad (\text{CE}) \tag{D.1}
$$

with $\rho$, $\delta$ computed from the record under the evaluation-point head matrix (certified fast path: recorded source state; canonical recompute and A: recomputed source state). Then, for $\tau = t, t-1, \dots, t-K+1$:

1. **Layer-2 step at $\tau$:** apply (C.2)–(C.4) with $g_\tau = g^{(2)}_\tau$ and the span activations $r^{(2)}_\tau, z^{(2)}_\tau, n^{(2)}_\tau, h^{(2)}_{\tau-1}$ (certified fast path: recorded cache values; canonical recompute and A: recomputed); accumulate layer-2 parameter gradients via (C.7)–(C.9) with $a_\tau = h^{(1)}_\tau$ (certified fast path: recorded; canonical recompute and A: recomputed layer-1 state); compute the input adjoint (C.6) and seed $g^{(1)}_\tau \mathrel{+}= \partial L / \partial a^{(2)}_\tau$ — the **layer-2-to-layer-1 cross-layer path**; propagate $g^{(2)}_{\tau-1}$ via (C.5).
2. **Layer-1 step at $\tau$:** apply (C.2)–(C.4) with $g_\tau = g^{(1)}_\tau$ and the span activations of layer 1; accumulate layer-1 parameter gradients via (C.7)–(C.9) with $a_\tau = x_\tau$ (recorded token ID); propagate $g^{(1)}_{\tau-1}$ via (C.5). The layer-1 input adjoint (C.6) — the gradient with respect to the data $x_\tau$ — **is not computed** (v1.3.1; no consumer: $x$ is fixed data), so the layer-1 chain step costs $3H^2 = 49{,}152$ mm_mac, not $3H^2 + 3HI$ (§E.3; v1.3.5 — with the corrected (C.5) the single $U_n^T \bar g^{n}$ matvec is shared between (C.4) and the carry term, replacing v1.3.4's $4H^2 = 65{,}536$ count).

For an **L1 event**, step 1 does not exist (the L1 error does not depend on any layer-2 state, so no gradient can flow into layer 2 within the declared objective — stated explicitly because it is a common point of confusion); only step 2 runs, seeded by $g^{(1)}_t = V_c^T \rho_{c,t}$.

At $\tau = t - K + 1$ the propagated adjoints into $g^{(1)}_{t-K}$, $g^{(2)}_{t-K}$ are discarded (frozen floor). All parameter gradients accumulated over the span constitute $G$. Transposed matrix uses in the loop: $U^{(1)T}_r, U^{(1)T}_z, U^{(1)T}_n$ (every step), and for L2/CE additionally $U^{(2)T}_r, U^{(2)T}_z, U^{(2)T}_n, W^{(2)T}_r, W^{(2)T}_z, W^{(2)T}_n$ plus the head $V_c^T$ / $C^T$ — this list is exactly the set of **chain-read stores** (§D.6): the stores whose *values* the chain backward reads, and the subset that VP's certified fast path pins from the snapshot.

**$K = 1$ closed forms (corrected — review correction 1).** With $g = \partial e / \partial h_t$ and the candidate adjoint $\bar g^{n} = (1 - z) \odot (1 - n_t^2) \odot g$ from (C.2), define the reset-gate adjoint

$$
u_r \;:=\; r_t \odot (1 - r_t) \odot h_{t-1} \odot \bigl( U_n^T \bar g^{n} \bigr) \;=\; \bar g^{r}_t \quad \text{(identical to (C.4) at } \tau = t\text{)} .
$$

The corrected $K = 1$ reset-gate parameter gradients are then

$$
\nabla_{b_r} = u_r, \qquad \nabla_{W_r} = u_r\, a_t^T, \qquad \nabla_{U_r} = u_r\, h_{t-1}^T .
$$

The $n$-gate and $z$-gate $K{=}1$ forms of v1.0 are correct and retained (with $\bar g^{n}_i = (1 - z_i)(1 - n_{t,i}^2)\, g_i$ and $\bar g^{z}_i = (h_{t-1,i} - n_{t,i})\, z_i (1 - z_i)\, g_i$):

$$
\nabla_{b_n} = (1 - z)(1 - n_t^2) \odot g, \qquad
\nabla_{W_n[i,j]} \text{ contribution } = \bar g^{n}_i\, a_{t,j}, \qquad
\nabla_{U_n[i,j]} \text{ contribution } = \bar g^{n}_i\, r_{t,j} h_{t-1,j},
$$

$$
\nabla_{b_z} = (h_{t-1} - n_t) \odot z_t (1 - z_t) \odot g, \qquad
\nabla_{W_z[i,j]} \text{ contribution } = \bar g^{z}_i\, a_{t,j}, \qquad
\nabla_{U_z[i,j]} \text{ contribution } = \bar g^{z}_i\, h_{t-1,j}.
$$

**Defect note (what v1.0 got wrong).** v1.0 wrote the reset-gate forms with diagonal-only factors $U_n[i,i]$, e.g. $\partial h_{t,i}/\partial b_{r,i} = (1-z_i)(1-n_i^2)\,U_n[i,i]\,h_{t-1,i}\,r_i(1-r_i)$. That expression is the *scalar partial* $\partial h_{t,i}/\partial b_{r,i}$ — correct as such — but it is **not** the gradient contribution. Perturbing $b_{r,i}$ changes $r_i$, which enters the candidate preactivation of **every** unit $k$ through row $k$ of the dense $U_n$ ($s^n_k = \cdots + \sum_j U_n[k,j]\, r_j h_{t-1,j}$), so those units' adjoints $\bar g^{n}_k$ contribute cross-terms. The gradient requires the full column contraction $(U_n^T \bar g^{n})_i = \sum_k U_n[k,i]\, \bar g^{n}_k$; the diagonal-only form drops $\sum_{k \ne i} U_n[k,i]\, \bar g^{n}_k\, h_{t-1,i}\, r_i (1 - r_i)$. The $n$- and $z$-gate forms have no such cross-terms ($n_i$ and $z_i$ affect only $h_{t,i}$ within the step), which is why only the reset-gate trio was defective. For $K > 1$ the recursion (C.2)–(C.9) is used; the corrected $K{=}1$ forms are its $\tau = t$ special case and are validated against it in §F.3. Tests that **fail** on the diagonal-only form are mandatory (§F.3).

### §D.4 Update routing and sign convention

| Event class | Emitting channel | Head parameters updated | Layer-2 backbone updated | Layer-1 backbone updated |
|---|---|---|---|---|
| L1 | V1 or V14 | that head matrix + bias only | **no** (no path in the declared objective) | yes (K-chain) |
| L2 | V2 or V24 | that head matrix + bias only | yes (K-chain) | yes (cross-layer K-chain) |
| CE | C | $C$, $b_C$ | yes (K-chain) | yes (cross-layer K-chain) |

No event class updates any non-emitting head (their errors do not appear in the declared objective), and no event class updates biases or matrices that do not lie on its gradient path. Under D17 this table is literal: the Adam step of an event includes exactly the parameters this table marks "updated".

**Sign convention (explicit).** Every applied update is a descent step on the declared local objective:

$$
\theta \leftarrow \theta - \eta \, G \qquad \text{(per-parameter, via the shared optimizer, §D.9)}
$$

Worked examples of the sign: for a V2 event, $V_2 \leftarrow V_2 - \eta\, \rho_{2,t} (h^{(2)}_t)^T$ with $\rho_{2,t} = p_{2,t} - y_{2,t}$ — a positive residual (over-prediction) decreases the weights that amplified the source state. For a CE event, $\delta^C_t = q_t - \mathrm{onehot}(x_{t+1})$; probability mass is moved toward the true token. For backbone gates, (C.2)–(C.4) inherit the sign of the upstream adjoint; a chain update moves gate parameters in the direction that would have reduced the emission-time error, under the declared surrogate of §D.2.

### §D.5 Saved emission records (v1.2: head-output cache fields; v1.3: update-counter sidecar, snapshot handle, certificate fields)

Per-step record (immutable, written once by the forward pass, shared between BPTT and EGC; see the ring below):

| Field | Size (f64) | Used by |
|---|---:|---|
| L1: $r^{(1)}_\tau, z^{(1)}_\tau, n^{(1)}_\tau, h^{(1)}_{\tau-1}$ | 4 × 128 | all chains (VP certified-fast-path coefficients; verification references) |
| L1: token ID $x_\tau$ | 2 B (int) | L1 chains (expands to one-hot for (C.7)) |
| L2: $r^{(2)}_\tau, z^{(2)}_\tau, n^{(2)}_\tau, h^{(2)}_{\tau-1}, h^{(1)}_\tau$ | 5 × 128 | L2/CE chains (VP certified-fast-path coefficients; verification references) |
| Head outputs $p_{1,\tau}, p_{14,\tau}, q_\tau$ | 3 × 65 | VP seeds for the token channels: $\rho = p - y$ and $\delta^C = q - \mathrm{onehot}$ are read from this cache under VP's certified fast path (v1.2/v1.3); verification references |
| Head outputs $p_{2,\tau}, p_{24,\tau}$ | 2 × 128 | VP seeds for the L2 regression channels (same role; v1.2/v1.3) |

Slot total (v1.2): 9,218 B (cell fields) + 3,608 B (five head outputs, float64) = **12,826 B** per step. (v1.1's 9,218 B figure omitted the head outputs — follow-up review correction 5.) v1.3: under VP's certified fast path the seed residual is a pure cache read from these fields; under a failed certificate VP recomputes the span and computes the forward head exactly as EGC-A does (§D.2a, §E.3).

Per-event record (unique to the event):

| Field | Notes |
|---|---|
| `event_id`, queue (L1/L2/CE), channel | identity; ledger keys |
| $t_{\text{pred}}$, $t_{\text{err}} = t_{\text{pred}} + d$, $\Delta$, $t_{\text{app}}$ | timing; deadline enforcement |
| error value $e_c$ (emission-time); mask value | trigger evidence |
| target payload | token IDs (V1/V14/C) or detached 128-vectors (V2/V24) — frozen record data (§D.2) |
| source state(s) | $h^{(1)}_{t_{\text{pred}}}$ (L1) or $h^{(2)}_{t_{\text{pred}}}$ (L2/CE) — VP certified fast path and verification; A and the VP recompute obtain the source from the span |
| chain span reference | $[t_{\text{pred}} - K + 1,\, t_{\text{pred}}]$ into the per-step ring (L1-only ring for L1 events) |
| snapshot handle (VP only) | the pinned 28-tensor parameter snapshot $\theta^{(e)}$ (§D.6; COW-shared across events created without an intervening update; v1.3) |
| update counter at creation | the global parameter-update counter at $t_{\text{err}}$ (int64; v1.3) — the post-update-phase value of step $t_{\text{err}}$ (§D.10a) — one endpoint of the no-drift certificate (§D.2a) |
| `span_drift_free` | certificate outcome computed at application, before any chain computation (v1.3): sidecar counters of slots $t-K+1 \dots t$ all equal and equal to the creation counter (§D.2a); `false` forces the canonical recompute and is counted |
| status | pending / applied / discarded\_{deadline, cap, norm, nonfinite, evicted} |

**Step-record ring (v1.2; v1.3 sidecar).** Preallocated immutable array of $D = K + d_{\max} + \Delta_{\max} + 8$ slots ($d_{\max} = 4$, $\Delta_{\max} = 16$ → $D = 124$ at $K = 96$; 60 at $K = 32$), each slot **12,826 B** of shared step record (cell fields 9,218 + head outputs 3,608) **plus an 8 B update-counter sidecar (v1.3)** — the global parameter-update counter value at the step's **record phase**, i.e., before that step's own update phase (§D.10a), one endpoint of the no-drift certificate (§D.2a); ring-slot cost 12,834 B, while the shared §D.5 record schema itself is unchanged (the BPTT per-step cache is unaffected). Each slot is refcounted by pending events. On wraparound, a referenced slot is copied into the owning record (copy-on-evict, counted `discarded_evicted` never occurs silently — eviction copies are counted separately; an evict copy carries the full 12,834 B slot + sidecar). With the default timing, an event's span cannot be evicted before application (application occurs at most $t_{\text{pred}} + 20$; eviction of the span floor occurs at $t_{\text{pred}} - K + 1 + D \ge t_{\text{pred}} + 24$), so copies are expected to be zero; the bound is still implemented and counted. Under the §D.2 objective the chains read from the ring the floor states and the token IDs in all cases; VP's certified fast path additionally reads the recorded activations and head outputs, and the stored activations and head outputs always serve as verification references (conditional no-drift bit-identity, §D.2a, §F.3). Ring bytes: $124 \times 12{,}834 = 1{,}591{,}416$ B ≈ 1.518 MiB at $K = 96$; $60 \times 12{,}834 = 770{,}040$ B ≈ 0.734 MiB at $K = 32$ (§E.2).

### §D.6 EGC-VP versioning policy vs EGC-A (v1.3: full emission snapshot; v1.1/v1.2 subset history)

**v1.3 policy (D11, D19).** EGC-VP pins, per event, the **complete 28-tensor parameter vector** at event creation: the snapshot $\theta^{(e)}$ (1,850,904 B = 1.7652 MiB per distinct generation, §E.1). Snapshots are copy-on-write shared: events created without an intervening update reference the same generation (refcounted); an update to any tensor while pins are outstanding retains the old generation for the outstanding references (the live generation is the parameter store itself, §E.1, and is not double-counted). The worst-case live-snapshot memory over the three per-queue caps of 32 is derived in §E.2a: **177,686,784 B = 169.46 MiB** (cap-based; deadline-aware 148,072,320 B = 141.21 MiB). Snapshot lifetime: from record creation ($t_{\text{err}}$) until the chain is computed at application; release is transactional (§F.5). **Why all 28 and not the 14 chain-read stores:** (i) the canonical recompute — which now *defines* VP's gradient — evaluates the span forward, and the forward reads **all 28 tensors** (the v1.1/v1.2 fast path read only 14 because the recorded cache stood in for the forward; under drift it cannot); (ii) the no-drift condition quantifies over the whole vector — an update to $W^{(1)}$ or a bias breaks the cache identity exactly like an update to a chain-read store (§D.2a, Proposition 1), so a 14-store policy could neither detect all violating drifts nor reconstruct the declared 28-tensor evaluation point for the §F.3 finite-difference verification. (The v1.2 per-event subset table — 4 stores for an L1 event, 10 for an L2/CE event — is superseded; its per-store coupling analysis is moot under the full snapshot: every event pins every store, so the per-queue and per-tensor accountings coincide exactly, §E.2a.)

**The 14 chain-read stores (retained analysis — the values the chain backward *reads*).** The transposed adjoint matvecs (C.4)–(C.6), the carry update (C.5), and the head deltas (D.1) read the values of exactly these 14 stores; under the certified fast path they are pinned from the snapshot; under the canonical recompute they are the recompute's own parameter values (the snapshot or the live vector):

| Store | Shape | Bytes (f64) | Required by | Transposed use |
|---|---|---:|---|---|
| $V_1$ | (65,128) | 66,560 | L1 events | $g^{(1)} = V_1^T \rho$ |
| $V_{14}$ | (65,128) | 66,560 | L1 events | $V_{14}^T \rho$ |
| $V_2$ | (128,128) | 131,072 | L2 events | $V_2^T \rho$ |
| $V_{24}$ | (128,128) | 131,072 | L2 events | $V_{24}^T \rho$ |
| $C$ | (65,128) | 66,560 | CE events | $C^T \delta^C$ |
| $U^{(1)}_r, U^{(1)}_z, U^{(1)}_n$ | 3 × (128,128) | 393,216 | L1, L2, CE | recurrent adjoints in every layer-1 chain step (C.5), and $U^{(1)T}_n$ inside (C.4) |
| $U^{(2)}_r, U^{(2)}_z, U^{(2)}_n$ | 3 × (128,128) | 393,216 | L2, CE | layer-2 chain adjoints |
| $W^{(2)}_r, W^{(2)}_z, W^{(2)}_n$ | 3 × (128,128) | 393,216 | L2, CE | cross-layer input path (C.6) |
| **Total** | **14 stores** | **1,641,472 B = 1.565 MiB per generation** | | |

**Gradient assembly without value reads (why v1.1/v1.2 were arithmetically self-consistent).** The chain **never reads the values** of the remaining 14 tensors (all biases $b^{(\cdot)}_{\cdot}$ and all layer-1 input matrices $W^{(1)}_{\cdot}$): $W^{(1)T}$ would be needed only to differentiate with respect to the data $x_\tau$ — a gradient that is **not computed at all** (v1.3.1: skipped, no consumer; the layer-1 backward counts $3H^2$ mm_mac, §C.4/§E.3, v1.3.5) — and biases never appear in any matvec; $\nabla_{b} = \sum_\tau \bar g^{(\cdot)}_\tau$ and $\nabla_{W^{(1)}} = \sum_\tau \bar g^{(\cdot)}_\tau x_\tau^T$ are carried entirely by the adjoints and the data. That is why the v1.1/v1.2 non-versioning of those tensors never corrupted the fast path's *arithmetic* — the defect was semantic (an undetectable drift of the declared 28-tensor evaluation point; an unrecoverable FD base, §D.2a), and v1.3 removes it by versioning all 28. This remains the master §29 question ("do not assume only the readout matrices need pinning") answered constructively, now at the level the objective actually requires: **all 28 tensors are versioned per event**; the nine GRU matrices beyond the five readouts — the three layer-1 recurrent matrices, the three layer-2 recurrent matrices, and the three layer-2 input matrices — are the stores whose *values the chain reads*, and the remaining 14 are versioned because the declared evaluation point and its FD verification require them. The exactness of every gradient component is validated by FD around the evaluation point, perturbing all 28 tensors (§F.3).

**Per-event pin subsets — superseded (v1.3).** v1.2 pinned a channel-specific subset per event (4 stores for an L1 event, 10 for an L2/CE event; subset sizes 459,776 / 1,310,720 / 1,246,208 B per generation-set) and derived a cap-based live-version bound of 96,534,528 B = 92.06 MiB, a per-store maxima sum of 102,858,752 B (loose by a 6,324,224 B token-head-pair coupling), and a deadline-aware refinement of 76,595,200 B. That arithmetic was internally consistent, but the *policy* addressed only which stores the fast path **reads** — not the drift of the evaluation point itself (§D.2a). Under the v1.3 full snapshot the distinction disappears: every event pins all 28 tensors, the per-queue and per-tensor accountings coincide exactly (no coupling slack), and the recalculated bound is **177,686,784 B = 169.46 MiB** (§E.2a).

Snapshot lifetime (v1.3): from record creation ($t_{\text{err}}$) until the chain is computed at application; releases are transactional (§F.5, repairing the master §19 defects: validate → mutate refcount → free storage → mark handle → count, with invalid/duplicate attempts counted separately). Copy-on-write: any update to **any** tensor while pins are outstanding retains the old full-vector generation; outstanding references keep the creation-time snapshot alive, and events created without an intervening update share one generation.

**EGC-A (D11, O-9).** EGC-A pins and snapshots nothing. Its chain is the **canonical recompute form**: the span is recomputed from the frozen floor under the current parameters, and (C.2)–(C.9) run on the recomputed activations with current matrices everywhere. It is the exact gradient of the §D.2 surrogate at $\theta_{\text{app}}$ — the review-sanctioned current-weight scalar objective. It is **not** the v1.0 hybrid (recorded activations with current matrices), which is not the gradient of any declared scalar and is prohibited (§F.3 negative control). The two variants are mathematically distinct in every matrix read and in their evaluation points; no code path may make them silently coincide *except when the evaluation points genuinely coincide*: if no update occurred in $[t_{\text{err}}, t_{\text{app}})$, then $\theta_{\text{app}} = \theta^{(e)}$ and the two gradients must be **bit-identical** (§D.2; tested, §F.3). The runtime comparison therefore requires **bit-identity when no update occurred after creation** (guaranteed, §D.2); under drift the difference is generally expected to be nonzero but can be zero (flat or cancelling segment, §D.2) — a zero difference is recorded as such and is never evidence of no drift; the certificate and counters remain the drift detectors (§F.3 S4). What the *old* Stage 2.5.2 EGC-A computed remains UNVERIFIABLE (O-9, §0.4); the new definition is a declared choice, not a continuity claim.

### §D.7 Credit-span analysis (v1.1 — corrected indexing; review correction 2)

**Two distinct distances on Copy-64.**

1. **Benchmark copy distance (65).** The content symbol applied at episode offset $k \in [0, 63]$ reappears as the answer token at offset $65 + k$. This is the task's namesake dependency.
2. **Scored-target credit distance (64).** A scored prediction at episode offset $o \in [65, 128]$ (mask (B.5)) has target $x_{t+1}$ — the token at episode offset $o + 1$. For $o \in [65, 127]$ that target is the answer token at offset $o + 1 \in [66, 128]$, which repeats the content symbol **written** at episode offset $(o+1) - 65 = o - 64 \in [1, 63]$. The gradient of the loss at $t$ must therefore reach the cell application at $t - 64$ — the application that ingested that content symbol: temporal distance **64**.

**Chain-span requirement.** The chain span $[t - K + 1,\ t]$ must contain the write application at $t - 64$:

$$
t - K + 1 \;\le\; t - 64 \quad\Longleftrightarrow\quad K \;\ge\; 65 .
$$

The inclusive chain covering the write and the prediction is 65 cells: **$K_{\min} = 65$**. (v1.0's $K_{\min} = 66$ was off by one: it anchored the write at $t - 65$, using the benchmark copy distance and ignoring the $+1$ target shift of (B.6)–(B.8). The benchmark and mask are unchanged.)

**Position-by-position indexing (exhaustive over the 64 scored offsets; script-verified, Appendix B):**

| Episode offset $o$ | Target of the loss at $o$ | Matching write in the same episode | Credit distance |
|---|---|---|---|
| $65 \dots 127$ (63 offsets) | answer token at $o+1$, repeating content $o - 64$ | cell application at $o - 64 \in [1, 63]$ | 64 |
| $128$ (1 offset) | next episode's first content token (§B.4.3) | **none** — cross-episode | — |

Two consequences visible in the table: (i) content symbol 0 is never a scored target within its own episode — the position that would target it (offset 64) is the masked delimiter; (ii) the offset-128 position is a mechanically valid event (its error is computable) whose chain trains generic state maintenance and the readout, but no chain length can attribute it to a storage write.

**Per-channel spans.**

- CE and V1 ($d = 1$, token targets): distance 64 → $K \ge 65$.
- V14 ($d = 4$): target $x_{t+4}$ is the answer token at $o + 4$, repeating content at $o - 61$ → distance 61 → $K \ge 62$; valid only for $o \le 124$; for $o \in \{125, \dots, 128\}$ the target is cross-episode (4 positions per episode).
- V2/V24: targets are frozen recorded layer-1 states (D6); no separate write-position arithmetic applies to them; the binding requirement is set by the token channels.
- The **shared** chain length must serve the worst channel: $K_{\min} = 65$.

**Consequences for the two candidate $K$ values (O-11).**

- With the inherited-style $K = 32$: $32 < 65$ — **no event chain can reach any write cell.** EGC could then only train the read-out mechanism, the heads, and generic state maintenance — never the storage writes. This is a structural prediction, consistent with the old tanh EGC's near-chance Copy-64 results, and it should be treated as a testable hypothesis rather than silently accepted.
- With the recommended $K = 96$: every event chain spans the full write→target dependency with margin $96 - 65 = 31$ steps (cross-layer hops add no extra temporal depth because layer 2 consumes $h^{(1)}_\tau$ at the same $\tau$).
- **Cost of length:** chain norms multiply one-step Jacobians; the old diagnostic measured V24 chain norms up to $5.54 \times 10^{38}$ at $K = 32$-class mechanics (master §21). At $K = 96$, norm explosion is expected to be at least as severe; the only in-spec mitigation is D14 (discard and count). This is flagged as uncertain area §0.3.1.

Recommendation: primary comparison at $K = 96$; the $K = 32$ variant retained as a documented diagnostic if the reviewer prefers inherited comparability (O-11) — with the explicit structural caveat above. Either choice must be recorded in the run configuration before any comparison run.

### §D.8 Thresholds, histograms, stability statistics (structures locked, formulas deferred)

Per channel (5 channels): error histogram (64 fixed bins, log-scale, range $[10^{-8}, 10^{8}]$), adaptive threshold $\tau_c$, and stability statistics as **fixed arrays of shape (channels × age-bands × 2)** (sum/count pairs), never per-observation allocations — this directly repairs the master §18 stability-accounting defect that fabricated linear memory growth. Exact update formulas for $\tau_c$ and the age bands are an implementation-stage item to be **declared anew** at implementation (the old formulas are UNVERIFIABLE, O-6); the memory-relevant shapes are locked now so §E numbers hold.

### §D.9 Optimizer semantics for delayed updates (D12, D17; O-2 UNRESOLVED)

All three systems share one optimizer configuration (Adam, lr $10^{-3}$). BPTT applies one Adam step per window on the window gradient (timeline §C.5a). EGC systems apply Adam steps at **application time**, using the delayed chain gradient $G$ as the gradient sample for that step, with **sparse-step semantics (D17)**: the step includes exactly the parameters on the event's gradient path (§D.4) — an L1 event steps layer-1 backbone plus the emitting head (82,881 elements), an L2 event both layers plus the emitting head (189,696), a CE event both layers plus $C, b_C$ (181,569); all other parameters, and their Adam moments, are untouched by that step (no momentum decay on non-path parameters). This makes §D.4's "no event class updates non-path parameters" literal under Adam. Declared consequences, stated so they cannot be mistaken for exactness claims:

- The Adam step itself is the exact declared equation of D18/OC-8. Its bias-correction counter $t$ is **per tensor**: it counts the Adam steps that tensor has received (the window index for BPTT's dense steps; the per-tensor application count under D17's sparse steps). The per-step scalars $\alpha_t$ and $\hat\varepsilon$ are `control`-class. (v1.2)
- Adam moments at application time do not reflect emission-time gradient statistics; this is part of the declared EGC semantics.
- EGC update count is mechanism-native (one per applied event) and will differ from BPTT's (one per window); the comparison holds the token budget, data, initialization, and optimizer constant and reports both update counts (master §39, §40).
- Parameters may change freely **before creation** (inside the span and between prediction and error availability — the drift cases of §D.2a) **and between creation and application**. EGC-VP stays exact for its surrogate at the emission snapshot **by construction**: the snapshot freezes the declared 28-tensor evaluation point and the chain recomputes the span from the frozen floor under it; the certified fast path is bit-identical to that recompute exactly when the no-drift certificate passes (Proposition 2, §D.2a). EGC-A's surrogate is defined at application-time weights and is evaluated by full recompute.
- Fallback if the reviewer prefers maximum simplicity: plain SGD with fixed $\eta$ for **all three** systems (identical across systems, trivially documented). This decision does not change any derivation above, only the applied update rule.

### §D.10 Event lifecycle invariants (declared now, tested in §F.5)

The per-step phase order that the deadlines, caps, snapshots, and counters follow is declared in §D.10a (v1.3.1; tie-break extended v1.3.2) and is normative for everything below.

- Every emitted event is counted exactly once in the ledger and ends in exactly one terminal state: $\text{fired} = \text{applied} + \text{discarded} + \text{pending}$ must hold after every processed token.
- Deadlines: an event is applied in the **update phase** of the first processing step $\ge t_{\text{app}}$ — before that step's feedback is recorded (§D.10a); if its queue discipline or the cap forces earlier resolution it is discarded with an explicit reason code. No silent drops.
- Application order (tie-break v1.3.2): pending events are processed in ascending $t_{\text{app}}$; events tied on $t_{\text{app}}$ are processed in ascending unique event ID (`event_id`, §D.5 — the ordering spans all three queues, since the ID is globally unique). Application is strictly sequential: each update — the chain evaluation where it reads current parameters (EGC-A), and the Adam step in every variant — sees the parameter vector left by the previous update (within the same phase and across phases); VP snapshots are fixed at creation and are unaffected.
- Certificate before chain (v1.3): at application, the no-drift certificate (§D.2a) is evaluated before any chain computation; a failed certificate forces the canonical recompute and is counted (`span_drift`); a passed certificate permits the fast path. No silent fast-path use.
- Non-finite or over-norm chain gradients (D14): discard with reason code `discarded_nonfinite` / `discarded_norm`; the ledger records the norm value. Hiding either class is prohibited (master §40).

### §D.10a Exact per-step processing order (v1.3.1; v1.3.2 — tied application times)

v1.3 left the relative order of same-step activities implicit. It is now fixed, and every rule that reads a snapshot, a counter, or a cap follows it. At every processing step of an EGC system, exactly this order:

1. **Record (forward).** The cell equations (A.1)–(A.4) and the five heads process the new token; the step record (§D.5) is written into ring slot $s$, including the update-counter sidecar — the value of the global parameter-update counter **at the record phase**, i.e., after every update applied at steps $< s$ and before any update applied at $s$.
2. **Apply due updates.** Pending events with $t_{\text{app}} \le s$ are applied in ascending $t_{\text{app}}$ order (§D.10); **events tied on $t_{\text{app}}$ are applied in ascending unique `event_id` order (v1.3.2)**, across and within all three queues. The applications of one phase run **strictly sequentially** — each update is applied to the parameter vector left by the previous application in that phase, so the next update sees the parameters left by the previous one (EGC-A's chain, which evaluates at the live vector, and both variants' Adam steps see it; VP's snapshot-fixed evaluation points are unaffected). Each application is: certificate → chain (certified fast path or canonical recompute) → Adam step; each applied Adam step increments the global counter exactly once (D17). Pending slots freed by these applications are immediately reusable by phase 3's cap checks.
3. **Receive feedback and save the model.** The channel errors $e_c(t)$ with $t_{\text{err}} = s$ are computed from the freshly written record; threshold and cap checks run; each emitted event's record is created and its snapshot $\theta^{(e)}$ — the live 28-tensor vector **as it stands after phase 2 of step $s$** — is acquired; the creation counter is the counter value after phase 2 of step $s$.

Consequences (the saved-model and update-counter rules follow this order):

- The snapshot $\theta^{(e)}$ taken at $s$ **includes** every update applied at $s$ (phase 2) and is final for step $s$: within a step, parameters change only in phase 2, so "the vector live at $t_{\text{err}}$" is unambiguous.
- **An update due exactly when feedback arrives** (another event's $t_{\text{app}}$ equal to this event's $t_{\text{err}}$) is applied **before** the new event's snapshot: the saved model is the post-update vector; the recorded cache was produced by the pre-update vector; the creation counter exceeds the span sidecars and the certificate **must fail**, forcing the canonical recompute — which evaluates the declared surrogate at the post-update snapshot and is exact (§D.2). Tested: §F.3 S6 (FD at $\theta^{(e_2)}$; the counter increment asserted to be exactly 1) and §F.5 item 8 (ledger order and snapshot identity).
- The certificate window is exactly "no applied Adam step in the **update phases** of processing steps $t{-}K{+}1 \dots t_{\text{err}}$": the sidecars of slots $t{-}K{+}1 \dots t$ are written in phase 1 of their steps, the creation counter in phase 3 of $t_{\text{err}}$; the counter is non-decreasing with one increment per applied update, so endpoint equality is equivalent to all-equality, and an update in any of those update phases necessarily increments a compared value (§D.2a). Both drift locations the v1.3 review names (inside the span; between $t$ and $t_{\text{err}}$) and the same-step coincidence above lie inside this window.
- **Tied application times (v1.3.2):** several events due in the same update phase — across all three queues or within one — are applied one at a time in ascending unique `event_id` order (§D.5); the next update sees the parameters left by the previous one (EGC-A's chain recomputes under the post-previous-update live vector; VP's evaluation point stays its creation snapshot, so VP's chain is unaffected while its Adam step lands on the sequentially evolved vector). Because $\Delta \ge 1$ (D10: $\Delta \sim \text{Uniform}\{1,\dots,16\}$), every application step lies strictly after every compared span window has closed ($t_{\text{app}} \ge t_{\text{err}} + 1$), so same-phase applications never retroactively change any certificate evaluated in that phase — each certificate still compares only recorded counters. Tested: §F.3 S7, §F.5 item 9.
- **BPTT has no per-step update phase and no feedback phase**: its only parameter mutation is the per-window Adam step (§C.5a step 5), which increments the same global counter. The three systems are separate arms (one BPTT, two EGC); no system mixes per-step event updates with window updates.
- Cap semantics: overflow (D10) is evaluated in phase 3, after phase 2's applications have freed pending slots — an event is never dropped for a cap that a same-step due application would have satisfied.

This order sharpens, without changing, the v1.3 statements it disambiguates: the §D.2a timeline row "event creation and snapshot acquisition", the §D.5 sidecar and creation-counter definitions, and §D.10's deadline bullet ("first processing step $\ge t_{\text{app}}$" — now explicitly the update phase of that step).

---
## §E Parameter and memory analysis

All numbers in this section are produced by `scripts/verify_stage26_counts.py` (Appendix B). Estimates are labeled ESTIMATE; nothing here is a measurement.

### §E.1 Parameter count and bytes (float64)

| Quantity | Value |
|---|---:|
| Parameters (28 tensors) | 231,363 |
| Parameter bytes | 1,850,904 B = 1.7652 MiB |
| Adam moments $m, v$ | 3,701,808 B = 3.5303 MiB |
| Transient gradient buffer | 1.7652 MiB |

### §E.2 Activation and runtime memory (v1.2 step-record schema; v1.3 snapshot bound and ring sidecar)

| Structure | Size | Notes |
|---|---:|---|
| BPTT per-step activation cache | 14,874 B/step | shared step record 12,826 B (cell fields 9,218 + head outputs 3,608, §D.5) + V2/V24 detached targets 2,048 B (total unchanged; decomposition restated, v1.2) |
| BPTT window $T_w = 256$ | ≈ 3.63 MiB | freed after the window update |
| Lookahead extension (D16) | transient, 4 layer-1-only cells per window | freed after the window's backward |
| EGC step ring, $K = 96$ | $D = 124$ slots ≈ 1.518 MiB | 12,834 B/slot (record 12,826 + 8 B update-counter sidecar, §D.5); $D = K + 4 + 16 + 8$ |
| EGC step ring, $K = 32$ | $D = 60$ slots ≈ 0.734 MiB | 12,834 B/slot incl. sidecar |
| Per-event unique record | ≤ ≈ 4.1 KB (+ one full 12,834 B slot copy only if copy-on-evict ever fires; expected zero; + snapshot handle — snapshot bytes counted in §E.2a, not here) | 2 source states + 2 targets + IDs/handles/counters |
| VP emission snapshot (28 tensors, v1.3) | 1.7652 MiB per distinct generation; COW-shared across events created without an intervening update | §D.6; replaces the v1.2 14-store pin generation |
| VP snapshot bound | **169.46 MiB** cap-based worst case (177,686,784 B; §E.2a) | per-tensor accounting coincides exactly (every event pins all 28 — the v1.2 6.03 MiB pair-coupling slack is gone); deadline-aware 141.21 MiB under declared-default timing; expected far lower; **measured live-snapshot bytes are reported at every checkpoint** |
| Thresholds/histograms/stability | fixed arrays, < 10 KB | §D.8 shapes |

### §E.2a VP emission-snapshot worst-case bound (v1.3 — recalculated for the §D.2a design; supersedes the v1.2 live-version bound)

**Model (v1.3).** Each event snapshots the complete 28-tensor vector at creation ($t_{\text{err}}$): 1,850,904 B = 1.7652 MiB per **distinct** generation (§E.1). Snapshots are COW-shared: events created without an intervening parameter update reference one generation; every applied update changes the live vector, so emissions separated by an application acquire distinct snapshots. Retained old generations are the overhead; the live generation is the parameter store itself (§E.1) and is not double-counted.

**Cap-based per-queue bound (primary; caps 32/32/32, D10).** Worst case, every pending event holds a distinct full-vector snapshot:

| Queue | Pending cap | Snapshot bytes (per event) | Worst-case retained bytes |
|---|---:|---:|---:|
| L1 | 32 | 1,850,904 | 59,228,928 B = 56.485 MiB |
| L2 | 32 | 1,850,904 | 59,228,928 B = 56.485 MiB |
| CE | 32 | 1,850,904 | 59,228,928 B = 56.485 MiB |
| **Total** | **96 pending** | | **177,686,784 B = 169.46 MiB** |

Distinctness itself is reachable — each application changes the live vector, so emissions separated by an application never share. Whether all 96 slots can be simultaneously pending with pairwise-distinct snapshots under the declared-default timing is the deadline refinement's question (below); the cap-based figure is the declared bound because the deadline distribution is an unresolved default (O-1).

**Per-tensor view (the same bound, per store).** Every event's snapshot includes every store, so the maximum number of distinct retained generations of **each** of the 28 tensors equals the maximum number of pending events — 96 (32+32+32). The per-tensor sum is therefore $96 \times 1{,}850{,}904 = 177{,}686{,}784$ B — **identical** to the per-queue total. Unlike v1.2's subset policy there is no coupling slack: v1.2's 6,324,224 B (6.03 MiB) slack existed only because each event pinned one head of a token-head pair while the pair shared one queue cap; with every event pinning all 28 tensors the two accountings coincide exactly. Both figures are **upper bounds, not measurements**.

**Deadline refinement (holds only under the declared-default timing).** With D10's defaults (at most one emission per channel per step; deadline delay $\Delta \le 16$, so an event stays pending at most 16 processing steps), at most 80 events can be simultaneously pending, and the CE queue — fed by a single channel — can hold at most 16 pending events. The tighter achievable bound is then $(32 + 32 + 16) \times 1{,}850{,}904 = 148{,}072{,}320$ B = 141.21 MiB. Because the deadline distribution is an unresolved default (O-1), the **cap-based 169.46 MiB remains the declared bound**. Measured live-snapshot bytes are reported at every checkpoint (§F.7) and are expected to be far below any of these bounds, because events emitted between two updates share generations.

The bound covers the retained generations only; the ring (1.518 MiB at $K = 96$, §E.2), the per-event records (≤ ≈ 4.1 KB each), and the thresholds/histograms (< 10 KB) are accounted separately.

Total resident ESTIMATE: Python + NumPy runtime (~80–150 MB) + model/optimizer (~5.3 MiB) + the structures above (worst case < 200 MiB, dominated by the §E.2a snapshot bound) — comfortably below the 4 GB laptop constraint **by estimate**. Master §2.10 applies: this is not a laptop test, and none may be claimed until the target-hardware run happens.

### §E.3 Operation taxonomy and canonical counts (v1.1 — complete accounting; review correction 7; v1.2 corrections 2–4; v1.3 — VP totals dual-valued by certificate outcome; v1.3.1 — the layer-1 input adjoint is neither computed nor counted; v1.3.5 — the (C.5) correction shares one $U_n^T$ matvec per layer step)

Categories (repairing master §17): `mm_mac` (dense matrix–vector MACs only), `rank1_mul` (outer products), `rank1_add` (rank-1 accumulation into gradient buffers), `vec_dot` (explicit dot products), `vec_reduce` (reductions: sums, maxima, argmaxes), `ew_mul`, `ew_add` (includes subtraction), `div`, `nonlinear` (exp/tanh/log/sqrt element applications), `control` (comparisons, indexing, masking decisions, one-hot construction; excluded from arithmetic totals), plus an estimated memory-traffic figure. **No mixed "arithmetic FLOPs" scalar is reported without its category breakdown.** Dense matrix MACs and vector operations are reported separately throughout.

**Counting conventions (declared; v1.0's elementwise tables were internally inconsistent with v1.0's own canonical rules and are corrected here — see the change log):**

- **OC-1.** A dense matvec is `mm_mac` with 1 MAC per matrix element; it produces a fresh output vector; vector sums are counted separately.
- **OC-2.** Preactivation $s = (W a + U h) + b$: 2 `ew_add` per element (pairwise sum of three vectors).
- **OC-3.** $\sigma(x) = 1/(1 + e^{-x})$: 1 `ew_mul` (negate) + 1 `nonlinear` (exp) + 1 `ew_add` (+1) + 1 `div`. $\tanh$: 1 `nonlinear`. All other elementwise ops are counted as they appear.
- **OC-4.** Backward reads the forward cache; quantities not cached ($(1-z)$, $r \odot h_{t-1}$, residuals) are recomputed and their ops counted.
- **OC-5.** Every gradient accumulation $A \mathrel{+}= B$: rank-1-shaped → `rank1_add`, 1 per element; vector-shaped (bias accumulations included) → `ew_add`, 1 per element.
- **OC-6.** Pairwise sums of $k$ vectors: $k - 1$ `ew_add` per element.
- **OC-7.** Losses, compute-all-mask-after (§B.6). Softmax (C head, every position): 1 `vec_reduce` (max) + 65 `ew_add` (subtract max) + 65 `nonlinear` (exp) + 1 `vec_reduce` (sum) + 65 `div`. CE loss per position: 1 `nonlinear` (log of the target component) + 1 `ew_mul` (negate) + 1 `ew_mul` (mask). Regression loss per head: residual (dim `ew_add`) + squares (dim `ew_mul`) + 1 `vec_reduce` (sum) + 1 `ew_mul` (×½) + 1 `ew_mul` (mask). The backward seed adjoints carry the same convention: $\delta^C_t = m_t\,(q_t - \mathrm{onehot})$ contributes 65 `ew_mul` per position and the regression seeds $m_t \rho_{c,t}$ contribute 65/128 each (386 total). (v1.1 counted only the regression seeds and omitted the 65 CE backward mask multiplications — correction 3 of the follow-up review.)
- **OC-8.** Adam per applied step (D18), exact declared equation — the α_t form, elementwise equal to Kingma–Ba Algorithm 1 ($\hat m = m/(1-\beta_1^t)$, $\hat v = v/(1-\beta_2^t)$, $\theta \leftarrow \theta - \eta\,\hat m/(\sqrt{\hat v} + \varepsilon)$ algebraically collapses to the form below with $\alpha_t = \eta\sqrt{1-\beta_2^t}/(1-\beta_1^t)$ and $\hat\varepsilon = \varepsilon\sqrt{1-\beta_2^t}$): $m \leftarrow \beta_1 m + (1{-}\beta_1) g$ (2 `ew_mul` + 1 `ew_add`); $v \leftarrow \beta_2 v + (1{-}\beta_2)\, g^2$ (3 `ew_mul` + 1 `ew_add` — the square $g^2$ is one of them); $\sqrt{v}$ (1 `nonlinear`); $\sqrt{v} + \hat\varepsilon$ (1 `ew_add`); $m/(\sqrt{v} + \hat\varepsilon)$ (1 `div`); $\times\,\alpha_t$ (1 `ew_mul`); $\theta \mathrel{-}=$ (1 `ew_add`). Total **6 `ew_mul` + 4 `ew_add` + 1 `div` + 1 `nonlinear`** per element; the per-step scalars $\alpha_t$, $\hat\varepsilon$ and the counter increment are `control`. (v1.1 declared "5 `ew_mul` + 3 `ew_add`": its own decomposition sums to 4 adds, and its 2-`ew_mul` $v$-update omitted the $g^2$ square — both corrected here, with all run-level optimizer totals recomputed.)
- **OC-9.** Gradient-norm reporting per window, per tensor: numel `ew_mul` (squares) + 1 `vec_reduce` (sum) + 1 `nonlinear` (sqrt) — **one reduction per tensor, 28 per window, not one per parameter** (v1.1's run-level figure contradicted this convention and is corrected in the run paragraph below).
- **OC-10.** `control` excluded from arithmetic totals.
- **OC-11.** `vec_dot`: zero occurrences in the steady-state training loop and EGC chains; used only in validation/test diagnostics and reported there.

Per GRU layer per step, forward ($H = 128$; $I = 65$ layer 1, $128$ layer 2):

| Category | Layer 1 ($I{=}65$) | Layer 2 ($I{=}128$) | Rule |
|---|---:|---:|---|
| mm_mac | 74,112 | 98,304 | $3HI + 3H^2$ |
| ew_add | 1,280 | 1,280 | $10H$ (OC-2: $6H$; σ: $2H$; $(1-z)$: $H$; state sum: $H$) |
| ew_mul | 640 | 640 | $5H$ (σ: $2H$; $r \odot h_{t-1}$: $H$; state update: $2H$) |
| div | 256 | 256 | $2H$ |
| nonlinear | 384 | 384 | $3H$ (2 exp + 1 tanh) |

Per GRU layer per step, backward:

| Category | Layer 1 | Layer 2 | Rule |
|---|---:|---:|---|
| mm_mac (adjoint matvecs) | 49,152 | 98,304 | Layer 1 (v1.3.5): $3H^2$ only — $U_n^T \times 1$ (shared between (C.4) and the (C.5) carry term), $U_z^T$, $U_r^T$; the three $W^{(1)T}$ matvecs are **not computed** (the input adjoint has no consumer, §C.4; v1.3.1–v1.3.4 counted $4H^2 = 65{,}536$ with a second $U_n^T$ for the uncorrected carry term; v1.3.1's own history: was 90,496 = $4H^2 + 3HI$). Layer 2: $3H^2 + 3HI$ — $U^{(2)T}_\cdot$ plus $W^{(2)T}_r, W^{(2)T}_z, W^{(2)T}_n$, whose outputs are the **required** cross-layer seed $\partial L/\partial a^{(2)}_\tau$ (C.6) and must not be removed. |
| rank1_mul | 74,112 | 98,304 | $3HI + 3H^2$ |
| rank1_add | 74,112 | 98,304 | $3HI + 3H^2$ (OC-5; **absent from v1.0**) |
| ew_mul | 1,536 | 1,536 | $12H$ ($11H$ adjoint products + $H$ recomputing $r \odot h_{t-1}$, OC-4) |
| ew_add | 1,280 | 1,536 | Layer 1 (v1.3.1): $10H$ ($9H$ + $H$ recomputing $(1-z)$, OC-4; bias accumulations $3H$, carried-adjoint sum $3H$; **no** input-adjoint sum — (C.6) is not computed for layer 1). Layer 2: $12H$ unchanged ($11H$ + $H$; includes the required input-adjoint sum $2H$). |

Heads and losses, per step (all five heads at every position; losses per OC-7):

| Category | Forward | Backward | Rule |
|---|---:|---:|---|
| mm_mac | 57,728 | 57,728 | five gemvs / five transposed adjoint matvecs |
| rank1_mul | 0 | 57,728 | five outer products |
| rank1_add | 0 | 57,728 | five accumulations (OC-5) |
| ew_add | 902 | 1,670 | fwd: biases 451 + softmax subtract 65 + residuals 386; bwd: δ 65 + residual recompute 386 + bias accumulations 451 + adjoint seeds 640 + cross-layer seed 128 |
| ew_mul | 396 | 451 | fwd: CE negate+mask 2 + squares 386 + ×½ 4 + masks 4; bwd: $m\rho$ scalings 386 + CE $\delta$ mask 65 (v1.2) |
| div | 65 | 0 | softmax |
| nonlinear | 66 | 0 | softmax exp 65 + CE log 1 |
| vec_reduce | 6 | 0 | softmax max+sum 2 + loss sums 4 |

**Per-token training totals (both layers + heads + losses):**

| Category | Per token |
|---|---:|
| mm_mac | 435,328 (forward 230,144 + backward 205,184) |
| rank1_mul | 230,144 |
| rank1_add | 230,144 |
| MAC-equivalents (mm_mac + rank1_mul) | **665,472** (v1.3.5: was 698,240 — the (C.5) correction removes the second per-layer-step $U_n^T$ matvec, 32,768/token; v1.3.1: was 723,200 — the layer-1 input-adjoint matvecs, 24,960/token, are no longer computed or counted, §C.4) |
| ew_add | 7,948 (v1.3.1: was 8,204 — the layer-1 input-adjoint sums, 256/token, are skipped) |
| ew_mul | 5,199 |
| div | 577 |
| nonlinear | 834 |
| vec_reduce | 6 |
| vec_dot | 0 (OC-11) |

*(v1.3.5) Backward per token = layer 1: 49,152 `mm_mac` ($3H^2$: one $U_n^T$ shared between (C.4) and the (C.5) carry term, no $W^{(1)T}$ matvecs — the input adjoint is not computed) + layer 2: 98,304 ($3H^2 + 3HI$; the $W^{(2)T}$ cross-layer matvecs are required) + heads: 57,728; the layer-1 backward `ew_add` stays $10H$ (no input-adjoint sums, v1.3.1). History: v1.3.1–v1.3.4 counted 65,536 / 114,688 (layer 1 carried a second $U_n^T$ matvec for the uncorrected (C.5) form); v1.3.1 dropped the input-adjoint matvecs and sums from 90,496 / $12H$. `ew_mul`, `div`, `nonlinear`, `vec_reduce`, `rank1_mul`, and `rank1_add` are unchanged by the (C.5) correction — only `mm_mac` moves (the shared matvec result is reused, and $r \odot (U_n^T \bar g^{n})$ is the same one `ew_mul` the uncorrected form spent on $r \odot \bar g^{n}$). Nothing in any declared objective read the skipped result: the gradients delivered are those with respect to the 28 parameters (§C.4, §C.5).*

**Per 120,000-token BPTT run** (469 windows: 468 full + one partial of 192 tokens): MAC-equivalents $7.98566 \times 10^{10}$ (v1.3.5: $120{,}000 \times 665{,}472$; was $8.37888 \times 10^{10}$ at v1.3.1–v1.3.4 and $8.6784 \times 10^{10}$ at v1.1–v1.3); rank1_add $2.7617 \times 10^{10}$; ew_add $9.5376 \times 10^{8}$ (was $9.8448 \times 10^{8}$); ew_mul $6.2388 \times 10^{8}$; div $6.9240 \times 10^{7}$; nonlinear $1.0008 \times 10^{8}$; vec_reduce $7.2 \times 10^{5}$. Optimizer (OC-8, 469 dense steps over all 231,363 elements, at the declared rates of 6 `ew_mul` + 4 `ew_add` + 1 `div` + 1 `nonlinear` per element): ew_mul $6.5106 \times 10^{8}$, ew_add $4.3404 \times 10^{8}$, div $1.0851 \times 10^{8}$, nonlinear $1.0851 \times 10^{8}$. Gradient-norm reporting (OC-9, per window, cumulated): ew_mul $1.0851 \times 10^{8}$, vec_reduce $1.3132 \times 10^{4}$ (28 per window — one per tensor), nonlinear $1.3132 \times 10^{4}$. Lookahead extension (D16): 1,876 layer-1-only forward cells = $1.3903 \times 10^{8}$ MAC-equivalents (0.174% of the run total; v1.3.5 denominator). 8 validation passes ≈ $9.5003 \times 10^9$ MAC-equivalents (forward mm only) plus per-position softmax/loss canonical ops and one argmax `vec_reduce` per position. Wall-clock ESTIMATE at an effective $(0.5{-}3) \times 10^9$ MAC/s for small-matrix NumPy work: roughly 0.5–3 minutes of pure compute per run on a modern desktop CPU, before Python-loop overheads; the real number must be measured (§G.4 records it). The count is $\Theta(\text{tokens})$ — independent of $T_w$ — because each token belongs to exactly one window.

**EGC per-event costs (v1.2 — head components completed; v1.3 — VP totals dual-valued by certificate outcome; v1.3.1 — chain steps exclude the never-consumed layer-1 input adjoint; v1.3.5 — chain steps carry the corrected (C.5) matvec sharing)** ($K = 96$; per applied event, MAC-equivalents = mm_mac + rank1_mul unless stated). Per chain step, backward: layer 1 = $49{,}152 + 74{,}112 = 123{,}264$ (v1.3.5; was 139,648 at v1.3.1–v1.3.4 and 164,608 before the v1.3.1 skip — the layer-1 chain step does not compute the input adjoint, §D.3, and carries one shared $U_n^T$ matvec); both layers = $319{,}872$ (was 352,640) (per-category chain-step detail, both-layer step: mm_mac 147,456, rank1_mul 172,416, rank1_add 172,416, ew_mul 3,072, ew_add 2,816; layer-1-only step: mm_mac 49,152, rank1_mul 74,112, rank1_add 74,112, ew_mul 1,536, ew_add 1,280).

Head backward per event (one head). v1.1's single "head delta + accumulation" figure collapsed the head adjoint matvec and the head-gradient outer product into one matvec-sized term; both are now counted, with their accumulation:

| Component | Categories | Token head ($V_1/V_{14}/C$) | 128-wide head ($V_2/V_{24}$) |
|---|---|---:|---:|
| Head adjoint matvec (seed: $V_c^T \rho$ or $C^T \delta^C$) | mm_mac | 8,320 | 16,384 |
| Head-gradient outer product ($\nabla_{V_c} \mathrel{+}= \rho\,\text{source}^T$) | rank1_mul | 8,320 | 16,384 |
| Accumulation into the gradient buffer | rank1_add | 8,320 | 16,384 |
| Seed residual/$\delta$ (once; see below) + bias accumulation | ew_add | 130 | 256 |
| **Head backward, MAC-equiv** | | **16,640** | **32,768** |

Mask convention inside event chains (declared): events exist only at $m_t = 1$ positions (D7), so the backward mask product is the identity and no separate mask multiply is counted in an event chain; the seed residual $\rho$ (or $\delta^C$) is computed exactly once per event — from the recorded head-output cache under VP's certified fast path; by the span recompute under a failed certificate (VP) and for A — and is shared by the matvec, the outer product, and the bias accumulation.

Forward head component (A always; VP only under a failed certificate — v1.2's unconditional "VP has no forward head computation" is superseded: VP's seed reads the recorded cache **only under the certified fast path**, §D.5): gemv $p = V_c h + b$ = mm_mac 8,320 (token head) or 16,384 (V2/V24) plus bias ew_add 65/128; for CE this is followed by the full softmax needed for $\delta^C$: 65 `ew_add` (subtract max) + 65 `nonlinear` (exp) + 65 `div` + 2 `vec_reduce` (max, sum).

Per-event totals ($K = 96$):

| Component | L1 event | L2 event | CE event |
|---|---:|---:|---:|
| Chain backward (identical for both variants; the certified fast path reads the cache, otherwise the recompute's own backward) | $K \times 139{,}648 = 1.3406 \times 10^7$ | $K \times 352{,}640 = 3.3853 \times 10^7$ | same as L2 |
| Head backward (adjoint matvec + head-gradient outer product) | 16,640 | 32,768 | 16,640 |
| Span recompute (A always; VP when the certificate fails, v1.3) | $K \times 74{,}112 = 7.1148 \times 10^6$ | $K \times 172{,}416 = 1.6552 \times 10^7$ | same as L2 |
| Forward head (A always; VP when the certificate fails, v1.3) | 8,320 | 16,384 | 8,320 |
| **VP total, certified fast path (no drift)** | $1.1850 \times 10^7$ (11,849,984) | $3.0740 \times 10^7$ (30,740,480) | $3.0724 \times 10^7$ (30,724,352) |
| **VP total, recompute (drift) = A total** | $1.8973 \times 10^7$ (18,973,056) | $4.7309 \times 10^7$ (47,308,800) | $4.7285 \times 10^7$ (47,284,608) |

Elementwise per-event totals beyond MAC-equivalents (VP certified fast path; chain + head components; v1.3.1): ew_add 123,010 (L1) / 270,592 (L2) / 270,466 (CE) (was 147,586 / 295,168 / 295,042 — the layer-1 chain steps no longer include the input-adjoint sums); rank1_add 7,123,072 (L1) / 16,568,320 (L2) / 16,560,256 (CE) (unchanged); ew_mul is chain-only (147,456 L1; 294,912 L2/CE; unchanged). Under a failed certificate VP — like A — adds the span-recompute elementwise ops (per cell, layer 1: 1,280 `ew_add` + 640 `ew_mul` + 256 `div` + 384 `nonlinear`; both layers double them) and the forward-head ops (bias `ew_add`; CE softmax 65 `ew_add` + 65 `nonlinear` + 65 `div` + 2 `vec_reduce`).

Sparse Adam application per event (D17, OC-8 rates: 6 `ew_mul` + 4 `ew_add` + 1 `div` + 1 `nonlinear` per element): L1 82,881 elements; L2 189,696; CE 181,569. Total EGC compute is Σ over applied events of (fast-path or recompute per-event cost by certificate outcome) + per-event Adam, reported from measured applied-event and certificate-outcome counts — no invented event rate or drift rate appears here (§0.3.5).

### §E.4 Snapshot requirements (summary)

- BPTT: no snapshots beyond the window activation cache and the transient D16 extension (§E.2).
- EGC (both variants): per-step ring (with the v1.3 update-counter sidecar) + per-event records (§D.5); the ring is the only shared activation store and its eviction policy is copy-on-evict with counters.
- EGC-VP additionally (v1.3): the full 28-tensor emission snapshot per event (§D.6), COW-shared by generation, transactional release; the update-counter sidecar and the certificate state per event.
- EGC-A: nothing beyond the ring and records — its evaluation point is the live vector by definition.

### §E.5 Computational implications for the laptop objective

At the specified scales, memory is not the binding constraint by estimate; wall-clock is dominated by Python/NumPy call overhead on small matrices rather than by arithmetic. Both claims require measurement on the target hardware before any laptop-feasibility statement (master §2.10, §40). The 4 GB laptop run is **not** part of the pilot's acceptance gates; it is a separate, later verification.

---

## §F Validation plan

### §F.0 Test-infrastructure requirements (repairs master §16/§20 defect classes)

1. **Explicit test registry.** A hardcoded registry list (id, function, group); the runner executes exactly the registry — no name-pattern discovery, so silent skips are impossible. The report must show `registered == executed == passed` and any skip must carry a registered reason and count as a failure of the report gate.
2. **Source binding.** The test report records the SHA-256 of the module under test; the future aggregator must check the **exact** required hash (not merely nonemptiness) and validate every top-level and nested configuration field against the expected configuration, and enforce the exact expected run-set before producing comparison tables (master §20).
3. **Independent FD reference.** Every finite-difference reference is computed by a separately written forward evaluation that shares no code with the implementation's backward path.
4. **Sabotage sensitivity.** Each gradient test suite must include at least one deliberate sign flip / dropped term applied to a copy of the backward code, and must demonstrably **fail** on it. A test that cannot fail is not a test (master §32).
5. **Driver integrity.** `--only` and `--phase` must count refused runs as failures; the driver compares every environment and configuration field, including vocabulary-policy fields (master §20).

### §F.1 Forward correctness tests

- Fixed small deterministic inputs (specified token sequences, $H = 128$ and a reduced $H = 16$ variant); several steps; hand-computable expected values.
- Compare every implemented quantity against an independently written reference forward: $r_t$, $z_t$, $n_t$, $h_t$ for both layers, all five head outputs.
- Orientation/convention detection: the test must fail under (a) reset-after convention, (b) transposed $U$ storage, (c) $z$ interpreted as the candidate gate — each is a mandatory negative control.

### §F.2 BPTT gradient checks (central differences)

- **Configurations:** reduced fast config ($H = 16$ both layers, $T_w = 16$, vocab 9) for exhaustive coverage, plus a full-size spot check ($H = 128$, $T_w = 32$, ≥ 64 sampled entries per tensor).
- **Coverage:** all 28 parameter tensors — every $W/U/b$ of both gates and candidate, both layers, all five heads. Sampling: all entries for biases; ≥ min(16, numel) random entries (fixed seed) per matrix.
- **Perturbation:** $\varepsilon_{ij} = 10^{-5} \max(1, |\theta_{ij}|)$, central differences on the declared window objective with the §C.6 freezing recipe (carries and targets frozen at the unperturbed values, **including the §C.5a extension-provided lookahead targets** — the FD must match the declared objective, not the true chained one).
- **Metric and tolerances:** relative error $|\hat g - g| / \max(10^{-6}, |\hat g|, |g|)$; pass if ≤ $10^{-6}$ on ≥ 99% of checked entries and ≤ $10^{-4}$ absolute worst; any systematic failure pattern (e.g., ≈ 2.0 ratio ⇒ sign error) is a bug, not noise.
- **Multi-window:** the §C.6 two-window protocol; additionally verify that each window's gradient is invariant to a *separate* perturbation of the other window's parameters (frozen-leaf semantics).
- **Boundary carry test:** verify that no gradient component depends on the frozen carry (perturb the carry → gradient unchanged; the FD of the declared objective confirms).
- **Cross-layer:** perturb layer-2 tensors and confirm nonzero, FD-matching components in layer-1 gradient accumulators, and vice versa (layer-1 parameters must influence layer-2 head losses through $a^{(2)}_t$).
- **Update-between-windows:** apply an Adam step after window A and re-verify window B's gradient against FD at the updated parameters (the §C.5a semantics).

### §F.3 EGC local-derivative checks (v1.1; v1.3 — drift counterexample suite and certificate tests; v1.3.1 — S6 same-step coincidence; v1.3.2 — S7 tied application times; v1.3.3 — S7 gradient-comparison recording)

- **FD reference (rewritten).** An independently written span evaluation: from the frozen record $\mathcal{A}^\ast$ (floor states, token IDs, targets, mask), run the cell equations and the channel head under the perturbed parameters and return the loss value. Shares no code with the implementation's chain.
- **VP check (v1.3):** central FD of $e^{\text{surr}}_c(\theta; \mathcal{A}^\ast)$ around the emission snapshot $\theta^{(e)}$, perturbing sampled entries of **all 28 tensors** (the snapshot's values are the perturbation base — this is why all 28 are versioned, §D.2a). The implementation's $G$ — computed by the canonical recompute, or by the certified fast path when the certificate passes — must match.
- **A check:** central FD around $\theta_{\text{app}}$, the reference recomputing the span under perturbed current weights; the implementation's recompute-chain $G$ must match.
- **Bit-identity (conditional, v1.3):** under the no-drift condition, recompute the span at $\theta^{(e)}$ from the record; every activation and the surrogate value must equal the recorded cache and the recorded error **bit-identically** (Proposition 1, §D.2a). Under drift the identity is **expected to fail** (the divergence is expected, not guaranteed — §D.2a) — the test asserts that the certificate detects the drift, not that the cache coincides.
- **Diagonal-sabotage test (review correction 1):** a copy of the chain with $u_r$'s $(U_n^T \bar g^{n})$ replaced by the diagonal-only $U_n[i,i]\,\bar g^{n}_i$ form **must FAIL** the FD check whenever $U_n$ has off-diagonal mass (scenario built with dense random $U_n$); a zero-off-diagonal control ($U_n$ diagonal) must **PASS** in both forms (guards against a reversed test).
- **Stale-record negative control:** running the A-variant chain on recorded activations (the v1.0 hybrid) **must FAIL** the FD check at $\theta_{\text{app}}$ — and, new in v1.3, the same must hold for the uncertified cached fast path under the drift scenarios below; this proves the test distinguishes the prohibited pseudo-gradient from the declared objective.
- **Drift counterexample suite (v1.3 — the review's required test; must fail on any implementation that cannot meet the declared exactness claim).** Reduced fast config (§F.2 sizing), synthetic frozen records, $K$ small enough for exhaustive FD (the mechanisms are $K$-independent). Seven scenarios, each with the FD reference computed by the independent span evaluation around the declared evaluation point:
  - **S1 — drift inside the span:** a forced parameter update (a synthetic Adam step on randomly perturbed gradients) between the processing of two span positions. The certificate **must fail** (span sidecar counters differ); the cached-activation fast path applied in violation of the certificate **must FAIL** the FD check at $\theta^{(e)}$ (the cache mixes two parameter vectors; Proposition 1); the canonical recompute must **PASS**.
  - **S2 — drift between prediction and error availability:** no intra-span updates; a forced update after the prediction position's forward and before $t_{\text{err}}$. The certificate **must fail** (creation counter ≠ last span sidecar counter); the violated fast path **must FAIL** the FD at $\theta^{(e)}$; the recompute must **PASS**.
  - **S3 — no-drift control:** no updates in the window. The certificate **must pass**; the cache must equal the recompute **bit-identically** (Proposition 1); the fast path's $G$ must equal the recompute's **bit-identically**, and both must match the FD at $\theta^{(e)}$.
  - **S4/S5 — evaluation-point controls:** with a forced update strictly between creation and application, $G_{\text{VP}}$ (at the snapshot) and $G_{\text{A}}$ (at the live vector) must **each** pass their own FD and are **expected to differ** (generally expected, not guaranteed — §D.2) — the binding assertions are the two FD checks and the recorded counter divergence; an observed zero difference under drift is recorded as the §D.2 flat/cancellation case (reported, not by itself a failure, and never as evidence of no drift). With no update in $[t_{\text{err}}, t_{\text{app}})$, $\theta_{\text{app}} = \theta^{(e)}$ and $G_{\text{VP}}$ must equal $G_{\text{A}}$ **bit-identically** (same function, same point — the corrected §D.2 statement made testable).
  - **S6 — update exactly when feedback arrives (v1.3.1, §D.10a):** an event $e_1$ has $t_{\text{app}}$ equal to $t_{\text{err}}$ of event $e_2$ (feedback for $e_2$ arrives at the processing step where $e_1$ is due). The ledger must show $e_1$'s application recorded **before** $e_2$'s creation within that step; $e_2$'s snapshot must equal the post-$e_1$-update vector **bit-identically**; $e_2$'s creation counter must exceed its span sidecars by **exactly 1** (one applied Adam step; clean setup, no other updates); $e_2$'s certificate must **fail** and force the canonical recompute, which must **pass** the FD at $\theta^{(e_2)}$. Paired control: with $e_1$ due one step later, $e_2$'s certificate must **pass** and the fast path must be bit-identical to the recompute.
  - **S7 — tied application times (v1.3.2; EGC-A arm corrected v1.3.3, §D.10a):** two events $e_a, e_b$ are due in the **same update phase** (equal $t_{\text{app}}$, both created earlier — possible since $\Delta \ge 1$, D10), with distinct unique event IDs and $\text{id}(e_a) < \text{id}(e_b)$. The ledger must show $e_a$'s application recorded **before** $e_b$'s within phase 2 of that step (both before phase 3); the global counter must increase by **exactly 2** across the phase (clean setup, no other updates; one Adam step per applied event, D17); both certificates are evaluated before any chain computation and, with no drift, must **pass** (their compared windows closed strictly before this step — the application step lies after every compared span window, since $\Delta \ge 1$, so same-phase applications cannot retroactively affect a certificate). VP arm: $e_b$'s computed $G$ must be **bit-identical** to a control run in which $e_a$ is due one step later (the snapshot fixes the evaluation point — a same-phase sibling must not move it). EGC-A arm: $e_b$'s chain must be evaluated using the parameter values **after $e_a$ has been applied** (the post-$e_a$ live vector — the next update sees the parameters left by the previous one), and $e_b$ must **pass its finite-difference check at exactly those parameter values** (the same values at which the chain ran). The comparison with the control's $e_b$ gradient is **recorded** in the run JSON, but equality is **not** a failure: two gradients can match even when the parameters changed (§D.2 — the flat-segment or cancellation coincidence), so the recorded comparison is evidence, never a gate; the binding assertions are the evaluation-point check and the FD check. Paired control (order source): with the two events' creation order reversed (so the other event holds the smaller ID), the ledger order must reverse with it — the order follows ascending event ID, not channel priority, queue membership, or insertion order.
  - **Sabotage sensitivity (§F.0.4):** a copy of the VP chain that skips the certificate and applies the cached fast path under S1/S2 drift **must fail** — a suite that cannot fail is not a test. Certificate refusals and outcomes are counted in the run JSON.
- Path coverage (master §32 list, extended): reset-gate derivatives with **off-diagonal $U_n$ mass** (all three $W/U/b$ per layer), update-gate derivatives, candidate derivatives, layer-1-only chains (L1 events), layer-2 chains, the layer-2→layer-1 cross-layer path (perturb $W^{(2)}_\cdot$ and $U^{(2)}_\cdot$; layer-1 gradient components must be nonzero and FD-matching), readout updates, bias updates.
- Sign correctness: the sabotage suite flips (a) the residual sign in one head, (b) one adjoint sign in (C.5); the EGC tests must fail on both.
- Historical-weight usage: after emitting an event, forcibly update all parameters (Adam step), then apply the event: VP's computed $G$ must be **bit-identical** to the pre-update computation **and** must equal the FD at the emission point (not the current point); EGC-A's is generally expected to differ from both (§D.2 — a zero difference under drift is possible and, if observed, is recorded, §F.3 S4), with the FD checks at the two points as the binding assertions. A test that cannot distinguish A from VP fails. (v1.3: this is scenario S4's mechanism — the snapshot is immune to post-creation updates; the certificate covers only the pre-creation window.)
- Non-circularity: no assertion inside the FD reference; the FD function returns values, the test compares them (master §32 last requirement).

### §F.4 Multi-window and snapshot tests (v1.3.4 — registry IDs; gate partition per §G.5)

- **[F4-MW-1 — BPTT Gate 0]** §C.6 protocol at two window lengths; truncation diagnostic reported.
- **[F4-SNP-1 — EGC gate]** Snapshot coexistence: run one BPTT window update between an event's creation and application (VP): the chain must still evaluate at the emission snapshot $\theta^{(e)}$ while the applied update lands on current parameters; refcounts and generation counters must reconcile exactly.
- **[F4-SNP-2 — EGC gate]** COW under forced updates: emit two events with the same snapshot generation; apply an update; verify both events still read the old generation, the live parameters read the new generation, and release accounting closes.
- **[F4-SNP-3 — EGC gate]** Snapshot sharing (v1.3): two events created without an intervening update must reference **one** shared generation (refcount 2), and both must compute gradients exact at the shared point (FD-checked).

### §F.5 Event lifecycle tests (master §33)

1. Emission binding: each event's record carries the correct $t_{\text{pred}}$, target values, and source states (verified against a shadow recomputation).
2. Delayed events use the correct emission record (no cross-event aliasing; stress with 1,000 randomized events).
3. Deadline and latency respected: $t_{\text{applied}} \ge t_{\text{app}}$, within the processing step.
4. Closure identity $\text{fired} = \text{applied} + \text{discarded} + \text{pending}$ asserted after every token across a stress run.
5. No duplicate application (per-event applied flag + full ledger scan), no premature application, no event loss (every id resolves), no leaked pin handles (refcount zero at end — v1.3: including 28-tensor snapshot handles), no use-after-free (pinned storage immutable and refcount-protected), exactly-once releases (double release is counted invalid and changes nothing).
6. Transactional release (repairs master §19): validate version/refcount → mutate refcount only if valid → free storage if appropriate → mark handle released only after success → count successful vs invalid vs duplicate separately. All five stages individually tested, including failed-release leaves-handle-unmarked.
7. Cap and overflow behavior: pending-cap overflow drops the new event with reason code (D10); deadline expiry discards with reason code; both counted and surfaced.
8. Same-step coincidence (v1.3.1, §D.10a): with an application and a creation (feedback + snapshot) due at the same processing step, the ledger shows the application in phase 2 and the creation in phase 3, in that order; the created event's snapshot equals the post-application parameter vector bit-identically; cap checks run after the applications freed pending slots. (The FD-level counterpart is §F.3 S6.)
9. Tied application times (v1.3.2, §D.10a): with several events due in the same update phase, the ledger records their applications strictly sequentially within phase 2, in ascending unique `event_id` order, before phase 3; the per-phase global-counter increment equals the number of applications (one Adam step each, D17); each application's ledger entry records its certificate outcome, chain form, and the parameter version it consumed (the previous application's output vector); freed pending slots are reusable by phase 3's cap checks exactly as in item 8. (The FD-level counterpart is §F.3 S7.)

### §F.6 Train/evaluation separation (master §34; v1.3.4 — registry IDs; gate partition per §G.5)

- **[F6-ISO-1a — BPTT Gate 0]** Complete state fingerprint over the BPTT state inventory (SHA-256 over parameters, optimizer moments, hidden states, streaming statistics) captured before and after every evaluation; must be identical.
- **[F6-ISO-1b — EGC gate]** The same fingerprint over the complete EGC state inventory (SHA-256 over parameters, optimizer moments, hidden states, event queues, histograms, thresholds, event counters, version-store state, saved records, streaming statistics — the full v1.1–v1.3.3 field list) captured before and after every evaluation; must be identical.
- **[F6-ISO-2 — BPTT Gate 0]** Aliasing regression: mutate every array returned by the evaluation path; verify the training state is unchanged (copy semantics).
- **[F6-ISO-3 — BPTT Gate 0]** Evaluation uses fresh states per validation episode (O-5) and its own buffers; evaluation op counts are tagged `eval` and excluded from training throughput.

### §F.7 Memory tests (master §35; v1.3.4 — registry IDs; gate partition per §G.5)

- **[F7-MEM-1a — BPTT Gate 0]** Category registry: every tracked structure is registered exactly once; the registry itself asserts no double counting (repairs master §18 double-count); at BPTT Gate 0 the registry covers the BPTT-tracked structures.
- **[F7-MEM-1b — EGC gate]** (v1.3) the snapshot-generation table is one registered structure; shared generations are counted once, not per refcount.
- **[F7-MEM-2 — BPTT Gate 0]** Historical peaks are stored in a separate report field and never summed into current live memory.
- **[F7-MEM-3 — EGC gate]** Stability metadata: fixed arrays (§D.8); the test asserts the shape and that byte estimates derive from shapes, not observation counts.
- **[F7-MEM-4 — EGC gate]** Reservoirs/rings: preallocated NumPy arrays with declared capacity; byte count = capacity × itemsize; no Python lists of floats.
- **[F7-MEM-5 — BPTT Gate 0]** RSS: measured (`resource.getrusage`), reported separately from model-owned estimates.
- **[F7-MEM-6a — BPTT Gate 0]** Growth checkpoints: at every evaluation cadence (15,000 tokens), record current model bytes and RSS — a growth table per run JSON (the columns the BPTT system populates).
- **[F7-MEM-6b — EGC gate]** The same growth table at the EGC scope additionally records EGC runtime bytes, ring bytes, live-snapshot bytes (distinct generations and refcounts), and certificate outcomes so far.

### §F.8 Operation-accounting tests (v1.1 — extended; v1.3.1 — layer-1 backward closed forms; v1.3.4 — registry IDs, gate partition per §G.5)

- **[F8-OPC-1 — BPTT Gate 0]** For a fixed short stream, recorded per-category totals must equal independently recomputed closed-form counts (integer-exact, tolerance zero), forward and backward, training and eval tags — covering every §E.3 category the BPTT system exercises, including `rank1_add`, the loss/reduction ops (OC-7, including the 65 CE backward mask multiplications), the optimizer ops (OC-8, at the declared per-element rates 6 `ew_mul` + 4 `ew_add` + 1 `div` + 1 `nonlinear`), the reporting ops (OC-9, one reduction per tensor), and the v1.3.5 layer-1 backward closed forms (49,152 `mm_mac` = $3H^2$ and 1,280 `ew_add` = $10H$ per layer-1 backward/chain step — the input-adjoint matvecs and sums are neither computed nor counted, and the single $U_n^T$ matvec is shared between (C.4) and the (C.5) carry term; layer 2 at 98,304 / 1,536).
- **[F8-OPC-2 — EGC gate]** The v1.2/v1.3/v1.3.1 EGC structures are asserted against closed forms (Appendix B): the EGC per-event head components (adjoint matvec + head-gradient outer product + accumulation + seed/bias adds), the EGC forward-head component (gemv + bias; CE softmax), the VP dual per-event totals (certified fast path 11,849,984 / 30,740,480 / 30,724,352; recompute = A 18,973,056 / 47,308,800 / 47,284,608 — v1.3.5), the 12,826 B step-record schema with the 8 B update-counter sidecar (12,834 B ring slot; ring sizes 1,591,416 B at $K = 96$ and 770,040 B at $K = 32$), and the v1.3 emission-snapshot bound: 1,850,904 B per generation, cap-based 177,686,784 B (identical under the per-tensor accounting), deadline-aware 148,072,320 B.
- **[F8-OPC-3 — BPTT Gate 0]** `mm_mac` must contain no vector dots or norms (those go to `vec_dot`/`vec_reduce`) — the master §17 mixed-category defect is explicitly tested against.
- **[F8-OPC-4 — BPTT Gate 0]** The steady-state `vec_dot` count must be exactly zero (OC-11); any occurrence is a defect.
- **[F8-OPC-5 — BPTT Gate 0]** The v1.0 Appendix-B tautology is replaced by real requirement assertions (Appendix B): $K_{\text{main}} \ge K_{\min} = 65$; $K_{\text{diag}} < K_{\min}$ (documented structural limitation); gate-band ordering $1/65 < 3/65 < 1/8 < 1/2$; coverage $(T_w - 64)/T_w = 0.5$ at $T_w = 128$ and $0.75$ at $T_w = 256$; the trap zone $[3/65,\ 1/8]$ is non-empty.

### §F.9 Driver/aggregator integrity tests (v1.3.4 — registry IDs; gate partition per §G.5)

- **[F9-CFG-1 — BPTT Gate 0]** Configuration identity: every nested field compared; mismatch ⇒ run refused.
- **[F9-DRV-1 — BPTT Gate 0]** `--only`/`--phase` refusal counting (§F.0.5).
- **[F9-AGG-1 — BPTT Gate 0]** Aggregator: exact source-hash enforcement.
- **[F9-AGG-2 — both gates, at declared scope]** Aggregator: run-set completeness (exactly the expected standard runs) — at BPTT Gate 0 the expected set is the single §G.4 pilot run; at the EGC correctness gate it is re-exercised at full scope over the declared standard run set of §H.
- **[F9-AGG-3 — both gates, at declared scope]** Aggregator: rows failing the FLOPs-consistency check are **excluded** from comparison tables and listed separately (repairs master §20 flag-but-include behavior) — asserted at BPTT Gate 0 over the pilot's rows and re-exercised at the EGC correctness gate over the full comparison tables.

---

## §G Copy-64 pilot

### §G.1 Task definition (unchanged)

Exactly master §14/§36: episodes [64 content | delimiter | 64 content], content IDs uniform from {0…7}, delimiter ID 8, mask active only on the 64 answer positions, validation = 40 episodes = 5,160 tokens = 2,560 scored positions, metrics `acc65`, `acc8`, `pvalid` with their Stage 2.5.2 definitions. Nothing about the benchmark is altered for the GRU.

### §G.2 Reference points (all script-verified)

| Reference | Value | Meaning |
|---|---:|---|
| Uniform-65 sampling, `acc65` | 0.015385 | pure chance |
| 3× uniform chance | 0.046154 | minimum "beyond chance" evidence |
| Constant predictor, `acc65` | 0.125000 | **any** fixed symbol scores 1/8 on uniform content — a trivial policy |
| `acc8` chance | 0.125000 | 1/8 |
| `pvalid`, uniform-65 model | 0.123077 | 8/65 |
| Clear delayed-recall marker | 0.500000 | "clearly beyond trivial" |

**The 0.125 trap.** The old tanh BPTT's final `acc65` of 0.127 ± 0.006 (master §13) is statistically indistinguishable from the constant-predictor reference. A GRU pilot that lands near 0.125 has learned the marginal symbol distribution, **not** delayed recall. Every pilot conclusion must therefore be stated against both references, and 0.5 is used as the "clearly beyond trivial" marker. Note the ordering $1/65 < 3/65 < 1/8 < 1/2$ and that the zone $[3/65,\ 1/8]$ is non-empty (Appendix B asserts this): scores there are above uniform chance but at or below the trivial constant-symbol policy.

### §G.3 BPTT window selection (v1.1 — corrected coverage; master §37)

**Two distances (§D.7).** The benchmark copy distance is 65 (content offset $k$ → answer offset $65+k$); the scored-target credit distance is **64** (the target $x_{t+1}$ of a scored position at episode offset $o$ repeats the content written at episode offset $o - 64$). Window coverage is governed by the credit distance: a scored position trains its write iff the write application at $t - 64$ lies inside the same tiled window, i.e., iff the position's intra-window offset is $\ge 64$. With arbitrary tiling the exact asymptotic fraction of usable scored positions covered is $(T_w - 64)/T_w$ (the scored offsets equidistribute over intra-window offsets because $\gcd(129, T_w) = 1$ for $T_w \in \{128, 256\}$; Appendix B verifies this exhaustively over 2,560 episodes).

| $T_w$ | Coverage $(T_w-64)/T_w$ | Cost per token |
|---|---:|---|
| 128 | 0.5000 | equal (see below) |
| 129, episode-aligned | 1.0000 (all same-episode writes in-window; the offset-128 target remains cross-episode) | equal |
| **256 (chosen)** | **0.7500** | equal |

$T_w = 64$ — the old setting — has coverage $(64-64)/64 = 0$: it cannot connect any scored position to its write. Backward work per token is $\Theta(1)$ in $T_w$ under window tiling (each token belongs to exactly one window), so $T_w = 256$ costs the same per token as 128 while halving the uncovered fraction (25% vs 50% of usable scored positions train the read-out mechanism only, from the frozen carry); it also spans ≈ 2 episodes, matching the continuous-stream training condition, and it is one of the two candidates master §37 names. The episode-aligned $T_w = 129$ variant (100% coverage of same-episode writes) is retained in the escalation grid (§G.6) rather than as the default, because defaulting to episode-aligned windows would make every window start at an episode boundary — a systematically special carry distribution. Window alignment policy is O-4; the boundary-objective question is O-8 (owner approval required, §G.5).

### §G.4 Pilot protocol (v1.1 amendments marked)

- **System:** GRU + BPTT only, seed 1, single run. The pilot runs only after the §G.5 implementation preconditions are met and after **BPTT Gate 0** (§G.5, v1.3.4) has passed — it requires no EGC implementation and no EGC test results (§G.5).
- **Budget:** 120,000 training tokens — deliberately identical to the main-comparison candidate budget so that, if the pilot and BPTT Gate 0 pass, the run can stand as the seed-1 BPTT arm of the equal-budget comparison without rerunning (the comparison itself additionally requires the EGC correctness gate, §G.5). ESTIMATE of cost: order 0.5–3 minutes of dense compute on a desktop-class CPU (§E.3); the measured wall-clock and throughput are recorded in the run JSON; laptop timing is a separate later measurement.
- **Initialization (D13):** `Generator(PCG64(seed))`; Xavier-uniform $\mathcal{U}(\pm\sqrt{6/(\text{fan}_{\text{in}}+\text{fan}_{\text{out}})})$ drawn in the locked order $W^{(1)}_r, U^{(1)}_r, W^{(1)}_z, U^{(1)}_z, W^{(1)}_n, U^{(1)}_n$, then the layer-2 six, then $V_1, V_{14}, V_2, V_{24}, C$; $b^{(\ell)}_z = \mathbf{1}$ (no draw), $b^{(\ell)}_r = b^{(\ell)}_n = 0$, head biases 0. Rationale for $b_z = +1$: $z$ is the keep gate, so $\sigma(1) \approx 0.73$ gives the untrained state a multi-step half-life instead of the ~1-step half-life of $b_z = 0$; this is the standard keep/forget-gate bias heuristic transposed to this convention, and it is a hypothesis to be validated by the pilot, not an assumption of success (O-10). The identical draw sequence must reproduce bit-identical initial parameters for all three systems at a given seed (tested, §F.3/§G.4 fingerprint).
- **Optimizer:** Adam, lr $10^{-3}$ (D12, O-2). No clipping (D14).
- **Streams (D16):** training episodes from `Generator(PCG64(1001))` (seed 1); **the training stream materializes 120,004 tokens (budget + 4; the last 4 are target-only, §C.5a)**; validation from `Generator(PCG64(12345))`, fresh zero state per episode, all 129 tokens processed, 64 scored per episode (O-5, O-7).
- **Cadence:** evaluation every 15,000 streamed tokens → 8 evaluations; final partial window trains on its actual length so exactly 120,000 tokens are trained.
- **Recorded per checkpoint:** `acc65`, `acc8`, `pvalid`, window-gradient norms, loss terms, RSS, memory growth table (§F.7), wall-clock, tokens/s, op-category counters (§E.3), extension-cell counters (D16).

### §G.5 Implementation preconditions and acceptance criteria (v1.1 — review correction 6; v1.3.4 — BPTT/EGC gate sequencing)

**Preconditions (all required before any implementation or run).**

1. This revised specification (current revision) passes independent review (ChatGPT).
2. **Owner approval of the changed BPTT boundary objective (O-8):** frozen-leaf TBPTT is a new declared objective; its continuity with the Stage 2.5.2 carry-correction objective is UNVERIFIABLE (§C.5, §0.4).
3. Owner confirmation of the declared defaults for the pilot-critical open items O-4, O-5, O-7, O-10, O-12 (§0.2) — each is a new choice, not a transcription.

**BPTT Gate 0 — correctness before the BPTT-only Copy-64 pilot (v1.3.4; supersedes the v1.1 single Gate 0, which required all §F.3–§F.9 suites before Gate 1 — a sequencing conflict, since the §G.4/§G.7 pilot is GRU+BPTT only and cannot pass EGC suites while EGC remains unimplemented).** Must pass before Gate 1 is interpreted at all. In-scope registry (exact — see the mapping below): §F.0.1–§F.0.5; §F.1 (whole); §F.2 (whole); F4-MW-1; F6-ISO-1a; F6-ISO-2; F6-ISO-3; F7-MEM-1a; F7-MEM-2; F7-MEM-5; F7-MEM-6a; F8-OPC-1; F8-OPC-3; F8-OPC-4; F8-OPC-5; F9-CFG-1; F9-DRV-1; F9-AGG-1; F9-AGG-2 (pilot scope); F9-AGG-3 (pilot scope). Every registered test in scope passes; `registered == executed == passed` over the in-scope registry; no silent skips; §F.2 worst relative error ≤ $10^{-4}$ with ≥ 99% of entries ≤ $10^{-6}$. The pilot requires **no EGC implementation and no EGC test results**: §F.3, §F.5, and the EGC-scoped registry IDs (F4-SNP-1–3, F6-ISO-1b, F7-MEM-1b/3/4/6b, F8-OPC-2) are neither implemented nor executed for the pilot. Correctness and capability are reported as separate sections and never mixed.

**EGC correctness gate — before any EGC experiment or equal-budget comparison (v1.3.4).** In-scope registry (exact — see the mapping below): §F.3 (whole group — every scenario S1–S7 and every negative control); F4-SNP-1; F4-SNP-2; F4-SNP-3; §F.5 items 1–9; F6-ISO-1b; F7-MEM-1b; F7-MEM-3; F7-MEM-4; F7-MEM-6b; F8-OPC-2; F9-AGG-2 re-exercised at full scope (the declared standard run set of §H); F9-AGG-3 re-exercised at full scope (the full comparison tables). The §F.0 requirements remain in force for every EGC suite (sabotage sensitivity, §F.0.4, included). Every registered EGC test passes; `registered == executed == passed` over the EGC registry; no silent skips. No EGC run of any kind — implementation validation, diagnostic, escalation, or the equal-budget comparison — may start before this gate passes.

**Test-to-gate mapping (exact; v1.3.4).** Registry IDs are introduced by this revision for every previously mixed group; whole groups that were already single-mechanism (§F.1, §F.2, §F.3, §F.5) map at group level. The complete registry is the **union** of the two gates: this split **defers** EGC-specific tests to the EGC stage — it does not weaken, delete, or silently skip any test. Every requirement of §F.0–§F.9 as revised through v1.3.3 is asserted at exactly one gate, except F9-AGG-2 and F9-AGG-3, which are asserted at both gates at their declared scopes.

| Gate | In-scope registry (exact) |
|---|---|
| **BPTT Gate 0** — before the §G.4 BPTT-only Copy-64 pilot | §F.0.1–§F.0.5; §F.1; §F.2; F4-MW-1; F6-ISO-1a; F6-ISO-2; F6-ISO-3; F7-MEM-1a; F7-MEM-2; F7-MEM-5; F7-MEM-6a; F8-OPC-1; F8-OPC-3; F8-OPC-4; F8-OPC-5; F9-CFG-1; F9-DRV-1; F9-AGG-1; F9-AGG-2 (pilot run set); F9-AGG-3 (pilot rows) |
| **EGC correctness gate** — before any EGC run or equal-budget comparison | §F.3 (whole, S1–S7 + all negative controls); F4-SNP-1; F4-SNP-2; F4-SNP-3; §F.5 items 1–9; F6-ISO-1b; F7-MEM-1b; F7-MEM-3; F7-MEM-4; F7-MEM-6b; F8-OPC-2; F9-AGG-2 (full §H standard run set); F9-AGG-3 (full comparison tables); §F.0.1–§F.0.5 remain in force |

**Gate 1 — learning signal (single seed, 120k tokens).** Let $\mu_3$ = mean `acc65` over the last three evaluations (evaluations 6–8 of 8). The four references: uniform-65 chance $1/65 \approx 0.015385$; three-times-chance $3/65 \approx 0.046154$; constant-symbol predictor $0.125$; clear delayed-recall marker $0.5$. The five outcome bands below are **mutually exclusive and exhaustive over $\mu_3 \in [0, 1]$**; boundary values are assigned to the more conservative band. The trend modifier (rising = `acc65` strictly increasing across the last three evaluations) is **reported in every band but never changes the band or the action** — no outcome requires a rising trend to be interpretable, so every result, including non-rising ones, has a defined disposition.

| Band | Condition on $\mu_3$ | Reading | Action |
|---|---|---|---|
| G1-A Strong success | $\mu_3 \ge 0.5$ | Clear delayed-recall signal | Proceed to GRU-EGC derivation and implementation per plan; report curves. |
| G1-B Above-constant | $0.125 < \mu_3 < 0.5$ | Above the best trivial policy — genuine learning evidence, below the clear marker | Proceed to GRU-EGC derivation and implementation per plan; report curves and trend. |
| G1-C **Trap zone** | $0.046154 \le \mu_3 \le 0.125$ | Above $3\times$ uniform chance **but at or below the trivial constant-symbol predictor — not evidence of delayed recall** | Run the §G.6 escalation grid; EGC spec-level work may continue; EGC implementation gated on the grid outcome and an explicit reviewer decision. |
| G1-D Marginal | $0.02 < \mu_3 < 0.046154$ | Below $3\times$ uniform chance | Run the §G.6 escalation grid; EGC spec-level work may continue; EGC implementation gated on the grid outcome and an explicit reviewer decision. |
| G1-E At-chance flat | $\mu_3 \le 0.02$ | Indistinguishable from uniform chance | Record the **negative result** (preserved verbatim): "GRU+BPTT did not learn delayed copying beyond the constant-predictor regime at 120k tokens, seed 1, $T_w = 256$." Run the §G.6 grid once. If still at chance, EGC derivation proceeds only after an explicit reviewer decision, with the stated expectation that local delayed updates are a strictly weaker training signal than truncated BPTT. |

Every result in G1-C — including any value in $(0.046154,\ 0.125)$ and the value exactly $0.125$ — must be reported as "above uniform chance, at or below the constant-symbol predictor; not evidence of recall" in every table and summary; a value in $(0.125,\ 0.5)$ must be reported as "above the constant-symbol predictor, below the clear-recall marker". `acc8` and `pvalid` are monitored in parallel: `pvalid` above 0.123 with `acc8` above 0.125 indicates valid-symbol concentration before any correct recall — reported as diagnostics, never as success.

### §G.6 Pre-declared escalation grid (only if Gate 1 lands in G1-C, G1-D, or G1-E)

Four runs, seed 1, 120k tokens each, BPTT only, declared **before** execution and reported as diagnostics (never merged into the equal-budget comparison): lr in $\{3 \times 10^{-4},\ 3 \times 10^{-3}\}$ × window in {tiled $T_w = 256$, episode-aligned $T_w = 129$}. If any cell reaches the G1-B condition or higher, that configuration becomes the documented comparison configuration; otherwise the negative result stands with all four runs preserved.

### §G.7 What the pilot does not establish

One seed; no EGC system — the pilot requires no EGC implementation and produces no EGC test results (§G.5, v1.3.4); no laptop measurement; no generalization beyond Copy-64; no claim about EGC-A/VP; **no continuity with any Stage 2.5.2 behavior** (§0.4). A successful pilot says only: the backbone can be trained by truncated BPTT under this configuration, and BPTT Gate 0 held. A failed pilot is a preserved negative result, not a stage cancellation (master §3, §38).

---

## §H Deferred work and planned implementation artifacts

- **Planned files (to be created only after spec approval and the §G.5 preconditions):** `scripts/egc_nn260.py` (architecture + BPTT + EGC-A + EGC-VP), `scripts/test_stage260.py` (registry per §F.0), `scripts/run_stage260.py`, `scripts/aggregate_stage260.py`, `download/stage260_runs/`. Nothing has been written yet.
- **Equal-budget comparison (after the EGC correctness gate of §G.5 passes):** 3 systems × 3 seeds on Copy-64, 120k tokens, identical streams/init/cadence/metrics; reporting per master §39 (per-seed finals, mean ± sd, curves, operation categories, matrix MACs, vector reductions, wall-clock, throughput, measured RSS, itemized memory, snapshot costs, event ledger, non-finite events, failures, source hashes, complete configurations). Diagnostics (e.g., a $K = 32$ arm, the escalation grid) stay in a separate namespace. **No cross-stage comparability to Stage 2.5.2 is claimed (§0.4); historical Stage 2.5.2 numbers are context only.**
- **NTP and Shakespeare:** out of scope for the first Stage 2.6 implementation. The architecture and derivations here are task-agnostic; those tasks differ only in masks, streams, and vocabulary policy (Shakespeare: policy A, 62 active classes, and the unigram-baseline target-alignment defect of master §15 must be fixed when ported). Deferred to a later specification increment.

---

## Appendix A — Coverage map to master §42

| Required item | Where |
|---|---|
| A. Exact architecture, gate/bias conventions, shapes, heads, parameter list, checked count | §A.1–§A.5, script Appendix B |
| B. Forward derivation, both layers, heads, losses, shapes | §B.1–§B.5, (A.1)–(A.4), (B.5)–(B.9) |
| C. Full BPTT derivatives, temporal + cross-layer + head gradients, TBPTT boundary convention, exact window/update timeline, snapshots, declared objective | §C.1–§C.4, §C.5, §C.5a, §C.6 |
| D. EGC local Jacobians (corrected reset-gate forms), gate derivatives, cross-layer, L1/L2/CE paths, sign convention, records, declared A-vs-VP objectives, credit-span indexing | §D.1–§D.10 |
| E. Parameter count/bytes, activation bytes, snapshot requirements, VP emission-snapshot bounds, complete operation accounting | §E.1–§E.5 (incl. §E.2a) |
| F. Forward / FD / EGC / multi-window / snapshot / lifecycle / memory / op-accounting tests | §F.1–§F.9 (plus infrastructure §F.0); gate partition (BPTT Gate 0 vs EGC correctness gate) per §G.5 (v1.3.4) |
| G. Pilot budget, window, init/seeds, validation protocol, chance baselines, exhaustive acceptance criteria, implementation preconditions | §G.1–§G.7 |
| Explicit assumptions, uncertain areas, and source-unavailability provenance | §0.2 (O-1…O-12), §0.3, §0.4, §D.7 |
| Approval gate respected (no experiment code, no runs) | Document header, §G.5, §H |

## Appendix B — Verification script listing

The script below (`scripts/verify_stage26_counts.py`) generates and asserts every number quoted in this document. It contains no learning code; its only operations are integer/float arithmetic on declared constants. The v1.0 tautological assertion (`K >= delay+1 or K < delay+1`) has been replaced by real requirement assertions; the corrected credit-span indexing, coverage values, Gate-1 band ordering, and complete operation accounting are asserted; and the v1.2 corrections — the VP pin-subset and live-version bound arithmetic, the completed EGC per-event head costs, the CE backward mask multiplications, the exact Adam equation counts, the per-tensor OC-9 reductions, and the 12,826 B step-record schema — are each recomputed and asserted. The v1.3 revision additionally recomputes and asserts the emission-snapshot bound (1,850,904 B per generation; cap-based 177,686,784 B, identical under the per-tensor accounting; deadline-aware 148,072,320 B), the 8 B update-counter sidecar and the resulting ring sizes (12,834 B/slot; 1,591,416 B at $K = 96$; 770,040 B at $K = 32$), and the dual VP per-event totals (certified fast path vs recompute = the A totals). The v1.3.1 revision additionally asserts the corrected layer-1 backward closed forms (no input-adjoint matvecs or sums: 65,536 mm_mac = $4H^2$ and 1,280 ew_add = $10H$ per layer-1 backward/chain step), the resulting per-token totals (468,096 mm_mac; 698,240 MAC-equivalents; 7,948 ew_add) and 120k-run total ($8.37888 \times 10^{10}$ MAC-equivalents), and the recalculated EGC chain-step and per-event totals (139,648 / 352,640 per chain step; VP certified fast path 13,422,848 / 33,886,208 / 33,870,080; recompute = the A totals 20,545,920 / 50,454,528 / 50,430,336). The v1.3.2 revision changes nothing arithmetically — its two corrections (the tied-application order; the §D.2 genericity wording) alter no declared count — so the verifier below is byte-identical to the v1.3.1 listing and was re-run for v1.3.2 (`ALL ASSERTIONS PASSED`; output at `verification/verifier_output.txt`). The v1.3.3 revision likewise changes nothing arithmetically — its single correction (the §F.3 S7 EGC-A arm wording) alters no declared count — so the verifier below remains byte-identical and was re-run for v1.3.3 (`ALL ASSERTIONS PASSED`). The v1.3.4 revision changed nothing arithmetically — its single correction (the §G.5 BPTT Gate 0 / EGC correctness gate sequencing and the §F.4/§F.6–§F.9 registry IDs) altered no declared count — so the verifier remained byte-identical through v1.3.4. The v1.3.5 revision updates the verifier: the (C.5) n-path carry-adjoint correction (one shared $U_n^T$ matvec per layer step) changes the backward `mm_mac` closed forms (layer 1: 65,536 = $4H^2$ → 49,152 = $3H^2$; layer 2: 114,688 → 98,304), the per-token totals (468,096 → 435,328 `mm_mac`; 698,240 → 665,472 MAC-equivalents), the 120k-run total ($8.37888 \times 10^{10}$ → $7.98566 \times 10^{10}$), and the EGC chain-step and per-event totals (139,648 / 352,640 → 123,264 / 319,872 per chain step; VP certified fast path 13,422,848 / 33,886,208 / 33,870,080 → 11,849,984 / 30,740,480 / 30,724,352; recompute = A 20,545,920 / 50,454,528 / 50,430,336 → 18,973,056 / 47,308,800 / 47,284,608); it was re-run for v1.3.5 (`ALL ASSERTIONS PASSED`).

```python
#!/usr/bin/env python3
"""Stage 2.6 pre-implementation verification (spec v1.3.5, 2026-11-30).

Independent parameter-count and design-arithmetic checks for the REVISED
Stage 2.6 GRU specification. This script contains no learning code and is
not part of the experiment implementation. Every number quoted in
stage26_gru_spec.md (v1.3.1) is recomputed and asserted here so it can be
audited. The only operations performed are integer/float arithmetic on
declared constants; nothing is trained, generated, or measured.

v1.2 changes vs the v1.1 listing (the five follow-up review corrections):
  * VP live-version bound rebuilt from the three per-queue caps of 32 and
    the channel-specific pin subsets (L1 4 stores, L2 10, CE 10; no event
    pins all 14): cap-based per-queue bound 96,534,528 B = 92.0625 MiB
    (replaces v1.1's 51.7 MiB, which assumed one global 32-event pool in
    which every event pinned all 14 stores), plus the per-store worst-case
    table (sum of per-store maxima 102,858,752 B, loose by the 6,324,224 B
    token-head pair coupling) and the deadline-aware bound 76,595,200 B;
  * EGC per-event costs completed: head backward counts the head adjoint
    matvec AND the head-gradient outer product (v1.1 collapsed them into
    one matvec-sized term), and EGC-A counts the additional forward head
    computation (gemv + bias; CE adds the full softmax);
  * the 65 CE backward mask multiplications counted under
    compute-all-mask-after: backward head ew_mul 386 -> 451, per-token
    ew_mul 5,134 -> 5,199 (MAC-equivalent headline unchanged at 723,200);
  * Adam: exact declared equation (alpha_t form, elementwise equal to
    Kingma-Ba Algorithm 1) with recalculated per-element primitive counts
    6 ew_mul + 4 ew_add + 1 div + 1 nonlinear (v1.1 declared "5 ew_mul +
    3 ew_add", which both omitted the g^2 square in the v-update and
    contradicted its own decomposition, whose adds sum to 4); run-level
    optimizer totals recomputed accordingly;
  * gradient-norm reporting (OC-9): one vec_reduce per tensor = 28 per
    window (v1.1's run figure used one per parameter, contradicting its
    own convention);
  * EGC step-record schema: the five head outputs (3,608 B/step) are
    explicit fields; per-step record 9,218 -> 12,826 B; ring bytes
    updated accordingly (BPTT per-step total 14,874 B unchanged).

v1.3 changes vs the v1.2 listing (the EGC-VP exactness correction, spec
D.2a): the recorded-activation cache is NOT, under online parameter drift,
the evaluation of the declared span surrogate at a single parameter vector
(Proposition 1), so v1.2's unconditional fast-path claim is retracted.
  * VP pinning superseded by the emission snapshot: every event snapshots
    the COMPLETE 28-tensor vector at creation (1,850,904 B per distinct
    generation, COW-shared). Cap-based worst case 3 x 32 x 1,850,904 =
    177,686,784 B = 169.4553 MiB; the per-tensor accounting (96 distinct
    generations of each tensor) is IDENTICAL -- the v1.2 6,324,224 B
    token-head-pair slack is gone because every event pins every store;
    deadline-aware (32+32+16) x 1,850,904 = 148,072,320 B = 141.2128 MiB;
  * the ring slot carries an 8 B update-counter sidecar (the no-drift
    certificate): slot 12,826 -> 12,834 B; ring bytes 1,591,416 B (K=96)
    and 770,040 B (K=32); the shared step-record schema (12,826 B) and the
    BPTT per-step cache (14,874 B) are unchanged;
  * VP per-event totals are dual-valued: certified fast path (no drift)
    15,819,008 / 36,282,368 / 36,266,240; recompute under drift = the
    EGC-A totals 22,942,080 / 52,850,688 / 52,826,496 -- exactness is by
    construction (snapshot + span recompute), not by cache identity;
  * everything else (parameters, task math, coverage, operation
    accounting, Adam counts, head-cache schema) is unchanged from v1.2.

v1.3.1 changes vs the v1.3 listing (the final accuracy cleanup):
  * D.2 statements corrected (no arithmetic): the no-drift guarantee is
    one-directional (no update => recorded and recomputed values match;
    matching values under drift remain possible by coincidence, so no
    "iff" is claimed), and the G_VP - G_A difference (equation D.2 kept)
    can be zero even when the parameters changed -- a zero difference is
    never evidence of no drift (the counter certificate detects drift);
  * per-step processing order declared (spec D.10a: record -> apply due
    updates -> receive feedback and save the model); the sidecar is the
    counter at the record phase (before the step's own update phase) and
    the snapshot/creation counter is the post-update-phase value; new
    same-step coincidence test S6 (spec F.3). No arithmetic changes;
  * the layer-1 input adjoint is NOT computed (v1.3.1): the backward
    result for the original input x_tau is discarded because x is fixed
    data, so the three W^(1)T matvecs (3HI = 24,960 mm_mac) and the 2H
    input-adjoint sums (256 ew_add) are skipped per layer-1 backward
    step. Layer 2 is untouched (its W^(2)T matvecs are the required
    cross-layer path). Affected totals: layer-1 backward mm_mac
    90,496 -> 65,536 (4H^2) and ew_add 1,536 -> 1,280 (10H); per-token
    mm_mac 493,056 -> 468,096 and MAC-equivalents 723,200 -> 698,240;
    per-token ew_add 8,204 -> 7,948; 120k-run MAC-equivalents
    8.6784e10 -> 8.37888e10 and ew_add 9.8448e8 -> 9.5376e8; extension
    share 0.160% -> 0.166%; EGC chain steps: layer-1-only
    164,608 -> 139,648, both-layer 377,600 -> 352,640; VP certified
    fast-path per-event 15,819,008/36,282,368/36,266,240 ->
    13,422,848/33,886,208/33,870,080; recompute = A
    22,942,080/52,850,688/52,826,496 -> 20,545,920/50,454,528/50,430,336;
    VP ew_add per event 147,586/295,168/295,042 ->
    123,010/270,592/270,466; rank1_mul/rank1_add/ew_mul/div/nonlinear/
    vec_reduce, Adam, memory bounds and all v1.3 structures unchanged.

v1.3.5 changes vs the v1.3.4 listing (the adjoint-recursion correction):
  * (C.5) corrected: the n-path carry adjoint is r*(U_n^T*gbn) -- diag(r)
    acts AFTER U_n^T (the transpose of (C.1)'s n-path term); v1.3.4's
    printed U_n^T(r*gbn) applied diag(r) on the wrong side and is wrong
    whenever U_n has off-diagonal mass. Found by the BPTT-first
    implementation work unit's finite-difference checks (2026-11-30).
  * The corrected form shares ONE U_n^T matvec per layer step between
    (C.4) and the carry term: layer-1 backward mm_mac 65,536 (4H^2) ->
    49,152 (3H^2); layer 2 114,688 -> 98,304; per-token mm_mac
    468,096 -> 435,328 and MAC-equivalents 698,240 -> 665,472;
    120k-run MAC-equivalents 8.37888e10 -> 7.98566e10; extension share
    0.166% -> 0.174%; EGC chain steps: layer-1-only 139,648 -> 123,264,
    both-layer 352,640 -> 319,872; VP certified fast path
    13,422,848/33,886,208/33,870,080 -> 11,849,984/30,740,480/30,724,352;
    recompute = A 20,545,920/50,454,528/50,430,336 ->
    18,973,056/47,308,800/47,284,608. All elementwise counts, rank1
    counts, Adam, memory bounds, the parameter count and all v1.3/v1.3.1
    structures unchanged.
"""
import math

H = 128          # hidden dimension, both layers
I1 = 65          # layer-1 input dimension (one-hot token)
I2 = 128         # layer-2 input dimension (layer-1 hidden state)
OUT = 65         # token-space output width of token heads (Stage 2.5.2 convention)
B = 8            # float64 bytes per scalar


def gru_layer_count(I):
    """3 gates x (input matrix + recurrent matrix + joint bias)."""
    per_gate = H * I + H * H + H
    return 3 * per_gate


def head_count(rows, cols):
    return rows * cols + rows


# ---------------------------------------------------------------- parameters
n_L1 = gru_layer_count(I1)
n_L2 = gru_layer_count(I2)
heads = {"V1": (OUT, H), "V14": (OUT, H), "V2": (H, H), "V24": (H, H), "C": (OUT, H)}
n_heads = sum(head_count(r, c) for r, c in heads.values())
n_total = n_L1 + n_L2 + n_heads

assert n_L1 == 74_496, n_L1
assert n_L2 == 98_688, n_L2
assert n_heads == 58_179, n_heads
assert n_total == 231_363, n_total
print(f"[params] L1={n_L1}  L2={n_L2}  heads={n_heads}  GRU={n_L1+n_L2}  TOTAL={n_total}")
print(f"[params] float64 parameter bytes = {n_total * B} ({n_total*B/2**20:.4f} MiB)")
print(f"[params] Adam m+v state bytes    = {2 * n_total * B} ({2*n_total*B/2**20:.4f} MiB)")

# ------------------------------------------------------- Copy-64 task math
L = 64
EP = 2 * L + 1
assert EP == 129
assert 40 * EP == 5160 and 40 * L == 2560
copy_distance = L + 1      # content offset k reappears at answer offset 65+k (benchmark name)
assert copy_distance == 65
print(f"[task] episode={EP} tokens; validation 40x{EP}=5160 tokens, 40x{L}=2560 scored")
print(f"[task] benchmark copy distance (content k -> answer 65+k) = {copy_distance} steps")

# ------------------------- scored-position credit indexing (v1.1 correction)
# Losses (B.6)-(B.8) target x[t+1]; mask (B.5) scores episode offsets 65..128.
scored = list(range(65, 129))                # 64 scored positions per episode
write_of = {}
for o in scored:
    tgt_off = o + 1                          # target token sits at episode offset o+1
    if tgt_off <= 128:
        write_of[o] = tgt_off - 65           # answer token at tgt_off repeats content (tgt_off-65)
    else:
        write_of[o] = None                   # o = 128: next episode's first token; no same-episode write
assert set(write_of) == set(range(65, 129))
assert write_of[128] is None
for o in range(65, 128):
    assert write_of[o] == o - 64, (o, write_of[o])
    assert 1 <= write_of[o] <= 63            # content symbol 0 is never a scored target (delimited)
distances = {o - w for o, w in write_of.items() if w is not None}
assert distances == {64}, distances
credit_distance = 64
K_MIN = credit_distance + 1                  # inclusive chain must contain the write application
assert K_MIN == 65
print(f"[task] scored-position credit distance = {credit_distance} (target x[t+1] shift); "
      f"K_min = inclusive chain covering the write = {K_MIN}")

# ------------------------------------------- BPTT window coverage (corrected)
def empirical_coverage(Tw, episodes=2560):
    """Write-inside-window fraction over usable scored positions (pure index arithmetic)."""
    inside = total = 0
    for m in range(episodes):
        for o in scored:
            if write_of[o] is None:
                continue
            t = EP * m + o
            w = t - credit_distance          # stream position of the same-episode write
            total += 1
            s = Tw * (t // Tw)               # window containing t
            if s <= w <= s + Tw - 1:
                inside += 1
    return inside / total

for Tw in (128, 256):
    exact = (Tw - credit_distance) / Tw
    emp = empirical_coverage(Tw)
    assert abs(exact - {128: 0.5, 256: 0.75}[Tw]) < 1e-12, (Tw, exact)
    assert abs(emp - exact) < 1e-9, (Tw, emp, exact)
    print(f"[tbptt] T_w={Tw}: write-inside-window coverage = (T_w-64)/T_w = {exact:.4f} "
          f"(empirical over 2560 episodes: {emp:.6f})")
print("[tbptt] T_w=129 episode-aligned: every scored position has intra-window offset >= 65 > 64 "
      "-> coverage 1.0000 for same-episode writes (offset-128 target remains cross-episode)")

# ------------------------------- chain-length requirement assertions (real)
K_MAIN = 96    # recommended main comparison (D9)
K_DIAG = 32    # inherited-style diagnostic (O-11)
assert K_MAIN >= K_MIN, (K_MAIN, K_MIN)      # approved requirement: main K reaches the write cell
assert K_DIAG < K_MIN, (K_DIAG, K_MIN)       # documented structural limitation of the diagnostic
print(f"[egc] K_MAIN={K_MAIN} reaches the write cell with margin {K_MAIN-K_MIN}; "
      f"K_DIAG={K_DIAG} cannot reach it (margin {K_DIAG-K_MIN}) -- documented, testable hypothesis")

# ----------------------------------------------------- reference points / gates
p_u65 = 1 / 65
assert abs(p_u65 - 0.015385) < 1e-6
assert abs(3 * p_u65 - 0.046154) < 1e-6
assert abs(1 / 8 - 0.125) < 1e-12
assert abs(8 / 65 - 0.123077) < 1e-6
bands = [0.02, 3 * p_u65, 1 / 8, 0.5]
assert all(a < b for a, b in zip(bands, bands[1:])), bands   # Gate-1 bands ordered, disjoint, exhaustive
assert 3 * p_u65 < 1 / 8                                     # the 0.125 trap zone is non-empty
print(f"[refs] uniform-65 acc65 = {p_u65:.6f}; 3x-chance = {3*p_u65:.6f}; "
      f"constant-predictor = {1/8:.6f}; clear marker = 0.5")
print(f"[refs] trap zone [3x-chance, 1/8] = [{3*p_u65:.6f}, {1/8:.6f}] -- non-empty; "
      f"results there are NOT evidence of recall")
print(f"[refs] acc8 chance = {1/8:.6f}; pvalid uniform = {8/65:.6f}")

# ----------------------------- canonical operation accounting (E.3, OC-1..OC-11)
fwd_mm_L = lambda I: 3 * H * I + 3 * H * H          # 3 input gemv + 3 recurrent gemv
fwd_ewadd_L, fwd_ewmul_L, fwd_div_L, fwd_nonlin_L = 10 * H, 5 * H, 2 * H, 3 * H
# v1.3.1: the layer-1 input adjoint (gradient w.r.t. the data x_tau) is NOT
# computed -- x is fixed stream data and a leaf of every declared objective,
# so the gradient has no consumer (spec C.4/D.3/D.6). The three W^(1)T
# matvecs (3HI) and the 2H input-adjoint pairwise sums are skipped.
# v1.3.5: the corrected (C.5) n-path carry adjoint r*(U_n^T*gbn) shares the
# single U_n^T matvec with (C.4)'s gbr, so the per-layer-step backward mm
# count is 3H^2 (was 4H^2 = two U_n^T products at v1.3.1-v1.3.4). Layer 2
# keeps its three W^(2)T matvecs -- the cross-layer path (C.6) that seeds
# g^(1)_tau and must not be removed.
bwd_mm_L1 = 3 * H * H                       # U_n^T x1 (shared C.4/C.5), U_z^T, U_r^T (no W^(1)T)
bwd_mm_L = lambda I: 3 * H * H + 3 * H * I  # layer 2: + W_r^T, W_z^T, W_n^T (cross-layer seed)
bwd_rank_L = lambda I: 3 * H * I + 3 * H * H        # outer products == their accumulations (OC-5)
bwd_ewmul_L = 12 * H                        # 11H adjoint products + 1H cache recompute (OC-4)
bwd_ewadd_L1 = 10 * H                       # v1.3.1: no input-adjoint sum (was 12H incl. 2H)
bwd_ewadd_L2 = 12 * H                       # unchanged: input-adjoint sum 2H is required here

assert fwd_mm_L(I1) == 74_112 and fwd_mm_L(I2) == 98_304
assert bwd_mm_L1 == 49_152 and bwd_mm_L(I2) == 98_304
assert bwd_rank_L(I1) == 74_112 and bwd_rank_L(I2) == 98_304
assert (fwd_ewadd_L, fwd_ewmul_L, fwd_div_L, fwd_nonlin_L) == (1280, 640, 256, 384)
assert (bwd_ewmul_L, bwd_ewadd_L1, bwd_ewadd_L2) == (1536, 1280, 1536)

head_mm = 3 * OUT * H + 2 * H * H                   # V1,V14,C + V2,V24 (fwd gemv == bwd adjoint)
head_rank = head_mm                                  # 5 outer products == 5 accumulations
head_bias = 3 * OUT + 2 * H                          # 451 bias elements
assert head_mm == 57_728 and head_bias == 451
# heads forward per position (OC-7)
hf_ewadd = head_bias + OUT + (2 * OUT + 2 * H)       # biases + softmax subtract-max + residuals
hf_ewmul = 2 + (2 * OUT + 2 * H) + 4 + 4             # CE negate+mask + squares + x1/2 + masks
hf_div, hf_nonlin, hf_reduce = OUT, OUT + 1, 2 + 4   # softmax div / exp+log / max,sum + 4 loss sums
assert (hf_ewadd, hf_ewmul, hf_div, hf_nonlin, hf_reduce) == (902, 396, 65, 66, 6)
# heads backward per position
hb_mm, hb_rank = head_mm, head_rank
hb_ewadd = OUT + (2 * OUT + 2 * H) + OUT + (2 * OUT + 2 * H) + 5 * H + H
# v1.2 correction 3: the CE backward seed delta = m*(q - onehot) carries the same
# mask multiply as the regression seeds m*rho (compute-all-mask-after, OC-7).
# v1.1 counted only the 386 regression mask scalings; the 65 CE mask
# multiplications are added here (backward head ew_mul 386 -> 451).
hb_ewmul = 2 * OUT + 2 * H + OUT                     # m*rho scalings 386 + CE delta mask 65
assert (hb_ewadd, hb_ewmul) == (1670, 451)
assert hb_ewadd == 65 + 386 + 451 + 640 + 128        # delta; residual recompute; bias accumulations;
                                                     # five 128-wide adjoint seeds; cross-layer seed

tok_mm_fwd = fwd_mm_L(I1) + fwd_mm_L(I2) + head_mm
tok_mm_bwd = bwd_mm_L1 + bwd_mm_L(I2) + head_mm
tok_rank = bwd_rank_L(I1) + bwd_rank_L(I2) + head_rank
tok_ewadd = 2 * fwd_ewadd_L + hf_ewadd + bwd_ewadd_L1 + bwd_ewadd_L2 + hb_ewadd
tok_ewmul = 2 * fwd_ewmul_L + hf_ewmul + 2 * bwd_ewmul_L + hb_ewmul
tok_div = 2 * fwd_div_L + hf_div
tok_nonlin = 2 * fwd_nonlin_L + hf_nonlin
tok_reduce = hf_reduce
assert tok_mm_fwd == 230_144 and tok_mm_bwd == 205_184 and tok_rank == 230_144
assert (tok_ewadd, tok_ewmul, tok_div, tok_nonlin, tok_reduce) == (7948, 5199, 577, 834, 6)
mac_equiv = tok_mm_fwd + tok_mm_bwd + tok_rank
assert mac_equiv == 665_472
print(f"[ops] per token: mm fwd={tok_mm_fwd} bwd={tok_mm_bwd}; rank1_mul={tok_rank}; "
      f"rank1_add={tok_rank}; MAC-equiv={mac_equiv}")
print(f"[ops]   layer-1 backward skips the input adjoint (v1.3.1) and shares one U_n^T "
      f"between (C.4) and the (C.5) carry term (v1.3.5): mm {bwd_mm_L1} (3H^2, was "
      f"{4*H*H} at v1.3.1-v1.3.4 and {4*H*H + 3*H*I1} at v1.1-v1.3), ew_add {bwd_ewadd_L1} "
      f"(10H, was {12*H}); layer-2 backward {bwd_mm_L(I2)} incl. the required W^(2)T "
      f"cross-layer matvecs (was {4*H*H + 3*H*I2})")
print(f"[ops] per token elementwise: ew_add={tok_ewadd} ew_mul={tok_ewmul} div={tok_div} "
      f"nonlinear={tok_nonlin} vec_reduce={tok_reduce}; vec_dot=0 (OC-11); control excluded (OC-10)")

tok = 120_000
tot = mac_equiv * tok
assert tot == 79_856_640_000
n_windows = -(-tok // 256)
assert n_windows == 469 and 468 * 256 == 119_808 and tok - 468 * 256 == 192
print(f"[ops] 120k-token BPTT run = {tot:.4e} MAC-equivalents (dense mm + rank1_mul; "
      f"was 8.37888e+10 at v1.3.1-v1.3.4 and 8.6784e+10 before the v1.3.1 skip)")
print(f"[ops]   rank1_add={tok_rank*tok:.4e}  ew_add={tok_ewadd*tok:.4e}  ew_mul={tok_ewmul*tok:.4e}  "
      f"div={tok_div*tok:.4e}  nonlinear={tok_nonlin*tok:.4e}  vec_reduce={tok_reduce*tok:.4e}")

# Adam (OC-8, v1.2; D18): exact declared equation, alpha_t form, elementwise
# equal to Kingma-Ba Algorithm 1 (m_hat = m/(1-b1^t), v_hat = v/(1-b2^t),
# theta -= eta * m_hat/(sqrt(v_hat)+eps) algebraically collapses to the form
# below with alpha_t = eta*sqrt(1-b2^t)/(1-b1^t) and eps_hat = eps*sqrt(1-b2^t)).
#   m <- b1*m + (1-b1)*g      : 2 ew_mul + 1 ew_add
#   v <- b2*v + (1-b2)*g^2    : 3 ew_mul + 1 ew_add   (the g^2 square IS counted;
#                               v1.1's 2-mul v-update omitted it)
#   sqrt(v) 1 nonlinear; +eps_hat 1 ew_add; m/(...) 1 div; *alpha_t 1 ew_mul;
#   theta -= (.) 1 ew_add;  alpha_t / eps_hat are per-step scalars (control).
# Per-element totals: 6 ew_mul + 4 ew_add + 1 div + 1 nonlinear.
# (v1.1 declared "5 ew_mul + 3 ew_add": its own decomposition sums to 4 adds,
# and its 2-mul v-update omitted the g^2 square; both corrected here.)
adam_m_mul, adam_m_add = 2, 1
adam_v_mul, adam_v_add = 3, 1            # v1.2: g^2 square counted (was 2 ew_mul in v1.1)
adam_fin_mul, adam_fin_add, adam_fin_div, adam_fin_nl = 1, 2, 1, 1
adam_per_elem = (adam_m_mul + adam_v_mul + adam_fin_mul,
                 adam_m_add + adam_v_add + adam_fin_add,
                 adam_fin_div, adam_fin_nl)
assert adam_per_elem == (6, 4, 1, 1), adam_per_elem
adam_mul, adam_add, adam_div, adam_nl = 6 * n_total, 4 * n_total, n_total, n_total
assert (adam_mul, adam_add, adam_div, adam_nl) == (1_388_178, 925_452, 231_363, 231_363)
print(f"[ops] Adam per element (OC-8, D18): m 2mul+1add; v 3mul+1add (g^2 counted); "
      f"finalize 1mul+2add+1div+1nonlinear -> {adam_per_elem} (v1.1's 5mul+3add was "
      f"self-contradictory and omitted the square)")
print(f"[ops] Adam per window (OC-8) x{n_windows}: ew_mul={adam_mul*n_windows:.4e} "
      f"ew_add={adam_add*n_windows:.4e} div={adam_div*n_windows:.4e} nonlinear={adam_nl*n_windows:.4e}")
# grad-norm reporting (OC-9, v1.2): one reduction PER TENSOR, 28 per window
# (v1.1's run-level vec_reduce figure used one per parameter, contradicting OC-9)
assert 28 * n_windows == 13_132
print(f"[ops] grad-norm reporting per window (OC-9) x{n_windows}: ew_mul={n_total*n_windows:.4e} "
      f"vec_reduce={28*n_windows} (one per tensor, 28/window) nonlinear={28*n_windows:.4e}")
ext_cells = 4 * n_windows
ext_mac = ext_cells * fwd_mm_L(I1)
print(f"[ops] lookahead extension (D16): {ext_cells} layer-1-only forward cells = "
      f"{ext_mac:.4e} MAC-equiv ({ext_mac/tot*100:.3f}% of run total)")
evals = 8 * 5160 * tok_mm_fwd
print(f"[ops] 8 validation passes (forward mm only) = {evals:.4e} MAC-equivalents "
      f"(+ softmax/loss canonical ops per position, argmax reduce per position)")

# ------------------------------------------------------------ EGC structures
d_max, dA_max = 4, 16     # inherent target delays {1,4}; randomized deadline delay max
cell_bytes = 4 * H * B + 2 + 5 * H * B   # L1: r,z,n,h_prev + token id; L2: r,z,n,h_prev,h_in
assert cell_bytes == 9_218
head_cache = (3 * OUT + 2 * H) * B       # p1,p14,q (65 each) + p2,p24 (128 each), float64
assert head_cache == 3_608
# v1.2 correction 5: the five head outputs are explicit per-step-record fields
step_record = cell_bytes + head_cache
assert step_record == 12_826
# v1.3: each ring slot additionally carries the 8 B update-counter sidecar of
# the no-drift certificate (spec D.2a/D.5); the shared step-record schema and
# the BPTT per-step cache are unchanged. v1.3.1 (D.10a): the sidecar is the
# counter at the RECORD phase of the processing step -- before that step's own
# update phase; an event's creation counter is the post-update-phase value of
# its t_err step; the certificate therefore covers "no applied update in the
# update phases of steps t-K+1 .. t_err" exactly (counter arithmetic).
sidecar_bytes = 8
ring_slot = step_record + sidecar_bytes
assert ring_slot == 12_834
for K in (K_MAIN, K_DIAG):
    D = K + d_max + dA_max + 8
    print(f"[egc] K={K}: ring depth D={D} slots, slot={ring_slot} B "
          f"(record {step_record} + sidecar {sidecar_bytes}), ring bytes={D*ring_slot} "
          f"({D*ring_slot/2**20:.3f} MiB); shared record schema unchanged at {step_record} B")
tgt2_bytes = 2 * H * B                    # detached V2/V24 targets (BPTT window cache only)
per_step = step_record + tgt2_bytes
assert per_step == 14_874
print(f"[mem] BPTT per-step cache = step record {step_record} + V2/V24 detached targets "
      f"{tgt2_bytes} = {per_step} B (total unchanged; decomposition restated)")
Tw = 256
print(f"[mem] BPTT window T_w={Tw}: activation cache ~{per_step} B/step -> "
      f"{per_step*Tw/2**20:.2f} MiB")

# --------------- VP emission-snapshot bound (v1.3; spec D.2a / E.2a)
# v1.3 design: every event snapshots the COMPLETE 28-tensor vector at creation
# (t_err); snapshots are COW-shared across events created without an
# intervening update. The v1.2 per-event pin subsets (4/10/10 stores) and the
# resulting 92.06 MiB live-version bound are superseded. The 14 chain-read
# stores of spec D.6 remain the set the chain backward READS; their combined
# size is kept as a structural constant of that table.
b_token_head = OUT * H * B               # (65,128) matrix, float64
b_square_head = H * H * B                # (128,128) matrix, float64
ver_bytes = 3 * b_token_head + 11 * b_square_head   # V1,V14,C + V2,V24 + U1x3,U2x3,W2x3
assert ver_bytes == 1_641_472, ver_bytes
snapshot_bytes = n_total * B             # all 28 tensors, float64
assert snapshot_bytes == 1_850_904
QCAP = 32                                 # per-queue pending cap (D10): three queues
bound_l1 = QCAP * snapshot_bytes
bound_l2 = QCAP * snapshot_bytes
bound_ce = QCAP * snapshot_bytes
bound_total = bound_l1 + bound_l2 + bound_ce
assert (bound_l1, bound_l2, bound_ce) == (59_228_928, 59_228_928, 59_228_928)
assert bound_total == 177_686_784 and abs(bound_total / 2**20 - 169.455322265625) < 1e-9
# Per-tensor view: every event pins every store, so each of the 28 tensors has
# at most 96 distinct retained generations and the per-tensor sum equals the
# per-queue total EXACTLY (the v1.2 6,324,224 B token-head-pair coupling slack
# is gone: with full-vector snapshots there are no per-event subset differences).
gen_per_tensor = 3 * QCAP                 # 96 = 32 + 32 + 32
per_tensor_sum = gen_per_tensor * snapshot_bytes
assert per_tensor_sum == bound_total
slack = per_tensor_sum - bound_total
assert slack == 0
# Deadline-aware bound (holds only under the declared-default timing, D10):
# at most one emission per channel per step and Delta <= 16 pending steps give
# CE queue <= 16 pending (one channel feeds it); L1/L2 can reach their caps.
bound_deadline = (QCAP + QCAP + 16) * snapshot_bytes
assert bound_deadline == 148_072_320 and abs(bound_deadline / 2**20 - 141.2127685546875) < 1e-9
print(f"[egc] VP emission snapshot (v1.3): full 28-tensor vector = {snapshot_bytes} B "
      f"= {snapshot_bytes/2**20:.4f} MiB per distinct generation (COW-shared; "
      f"14 chain-read stores of D.6 total {ver_bytes} B = {ver_bytes/2**20:.3f} MiB)")
print(f"[egc] VP snapshot cap-based bound (caps 32/32/32): L1={bound_l1} L2={bound_l2} "
      f"CE={bound_ce} -> total {bound_total} B = {bound_total/2**20:.4f} MiB "
      f"(supersedes the v1.2 14-store live-version bound of 96,534,528 B; "
      f"live params already counted in E.1)")
print(f"[egc] per-tensor accounting: 96 distinct generations x {snapshot_bytes} B = "
      f"{per_tensor_sum} B -- IDENTICAL to the per-queue total (slack {slack}; the v1.2 "
      f"6,324,224 B pair-coupling slack is gone: every event pins all 28 stores)")
print(f"[egc] deadline-aware bound (Delta<=16, CE queue <= 16 pending): "
      f"{bound_deadline} B = {bound_deadline/2**20:.4f} MiB; the cap-based bound stays "
      f"the declared one (deadline distribution is an unresolved default, O-1)")
# No-drift certificate arithmetic (spec D.2a + D.10a): the certificate passes iff the
# per-slot update-counter sidecar is constant over slots t-K+1..t AND equal to
# the creation counter; the counter is non-decreasing, so endpoint equality is
# equivalent to all-equality, and any applied update in the update phases of
# steps t-K+1 through t_err (inclusive of t_err itself -- the update phase
# precedes feedback within a step, D.10a) necessarily increments a compared
# value. Both drift locations the review names (inside the span; between
# prediction t and error availability t_err) are detected, as is an update due
# exactly when feedback arrives (S6, spec F.3). A failed certificate forces the
# canonical span recompute and is counted; a passed one permits the fast path,
# bit-identical to the recompute (Proposition 2). This equivalence is exact in
# the COUNTER domain; matching SCORES under drift remain possible by
# coincidence (spec D.2) and are never used as a drift gate.

# ------------------------------- EGC per-event costs (v1.2; correction 2)
# v1.3.1: chain steps inherit the layer-1 backward correction (no input adjoint).
l1_chain = bwd_mm_L1 + bwd_rank_L(I1)             # 123,264 MAC-equiv per layer-1 chain step (v1.3.5)
l2_chain = bwd_mm_L(I2) + bwd_rank_L(I2)          # 196,608 MAC-equiv per layer-2 chain step
assert (l1_chain, l2_chain) == (123_264, 196_608)
assert bwd_mm_L1 + bwd_mm_L(I2) == 147_456                        # per-category detail
assert bwd_rank_L(I1) + bwd_rank_L(I2) == 172_416                  # rank1_mul == rank1_add
# Head backward per event: adjoint matvec AND head-gradient outer product
# (v1.1 collapsed the pair into one matvec-sized term).
head_bwd_tok = 2 * OUT * H         # token head: matvec 8,320 + outer product 8,320
head_bwd_h = 2 * H * H             # 128-wide head: matvec 16,384 + outer product 16,384
assert (head_bwd_tok, head_bwd_h) == (16_640, 32_768)
# Mask convention inside event chains: events exist only at m_t = 1 positions
# (D7), so no separate backward mask multiply is counted; the seed residual is
# computed once per event (cache read for VP, span recompute for A).
l1_recompute = fwd_mm_L(I1)                        # span recompute per step, layer 1 only
l2_recompute = fwd_mm_L(I1) + fwd_mm_L(I2)         # span recompute per step, both layers
K = K_MAIN
vp_l1 = K * l1_chain + head_bwd_tok
vp_l2 = K * (l1_chain + l2_chain) + head_bwd_h
vp_ce = K * (l1_chain + l2_chain) + head_bwd_tok
a_l1 = vp_l1 + K * l1_recompute + OUT * H          # + forward head gemv (A only)
a_l2 = vp_l2 + K * l2_recompute + H * H
a_ce = vp_ce + K * l2_recompute + OUT * H
assert (K * l1_chain, K * (l1_chain + l2_chain)) == (11_833_344, 30_707_712)
assert (K * l1_recompute, K * l2_recompute) == (7_114_752, 16_551_936)
assert (vp_l1, vp_l2, vp_ce) == (11_849_984, 30_740_480, 30_724_352)
assert (a_l1, a_l2, a_ce) == (18_973_056, 47_308_800, 47_284_608)
print(f"[egc] per-event MAC-equiv at K={K}: VP certified fast path L1={vp_l1} L2={vp_l2} "
      f"CE={vp_ce}; VP recompute under drift = A: L1={a_l1} L2={a_l2} CE={a_ce} "
      f"(exactness is by construction -- snapshot + span recompute -- not by cache "
      f"identity; spec D.2a; chain steps exclude the never-consumed layer-1 input "
      f"adjoint, v1.3.1; one shared U_n^T per layer step, v1.3.5)")
print(f"[egc]   chain step MAC-equiv: layer-1-only {l1_chain} (mm {bwd_mm_L1} + rank1 "
      f"{bwd_rank_L(I1)}, was 139,648 at v1.3.1-v1.3.4 and 164,608 before the v1.3.1 "
      f"skip); both-layer {l1_chain + l2_chain} (mm {bwd_mm_L1 + bwd_mm_L(I2)} + rank1 "
      f"{bwd_rank_L(I1) + bwd_rank_L(I2)}, was 352,640 at v1.3.1-v1.3.4 and 377,600)")
print(f"[egc]   head backward per event: token head {head_bwd_tok} "
      f"(adjoint matvec {OUT*H} + outer product {OUT*H}); 128-wide head {head_bwd_h} "
      f"({H*H} + {H*H}); A forward head adds gemv {OUT*H} (token) / {H*H} (128-wide)")
# Elementwise per-event totals (chain + head components; MAC-equiv excludes them)
ew_chain_l1 = K * bwd_ewmul_L                      # ew_mul per layer-1 chain step (unchanged)
ew_chain_l2 = K * 2 * bwd_ewmul_L
ewadd_chain_l1 = K * bwd_ewadd_L1                  # v1.3.1: 10H per layer-1 chain step
ewadd_chain_l2 = K * (bwd_ewadd_L1 + bwd_ewadd_L2)
rankadd_chain_l1 = K * bwd_rank_L(I1)
rankadd_chain_l2 = K * (bwd_rank_L(I1) + bwd_rank_L(I2))
vp_ewadd = (ewadd_chain_l1 + 130, ewadd_chain_l2 + 256, ewadd_chain_l2 + 130)
vp_rankadd = (rankadd_chain_l1 + OUT * H, rankadd_chain_l2 + H * H,
              rankadd_chain_l2 + OUT * H)      # CE accumulates the 65x128 C gradient
assert vp_ewadd == (123_010, 270_592, 270_466), vp_ewadd
assert vp_rankadd == (7_123_072, 16_568_320, 16_560_256), vp_rankadd
print(f"[egc]   VP elementwise per event, certified fast path (ew_add / rank1_add): L1 {vp_ewadd[0]} / "
      f"{vp_rankadd[0]}; L2 {vp_ewadd[1]} / {vp_rankadd[1]}; CE {vp_ewadd[2]} / {vp_rankadd[2]} "
      f"(ew_mul = chain only: {ew_chain_l1} L1, {ew_chain_l2} L2/CE; ew_add reduced by the "
      f"v1.3.1 input-adjoint skip: was 147,586/295,168/295,042); A adds the span-recompute "
      f"elementwise ops (per cell L1 1280/640/256/384 ew_add/ew_mul/div/nonlinear; both layers "
      f"double them) and the forward-head ops (bias ew_add; CE softmax 65 ew_add + 65 nonlinear "
      f"+ 65 div + 2 vec_reduce)")
adam_L1 = n_L1 + (OUT * H + OUT)
adam_L2 = n_L1 + n_L2 + (H * H + H)
adam_CE = n_L1 + n_L2 + (OUT * H + OUT)
assert (adam_L1, adam_L2, adam_CE) == (82_881, 189_696, 181_569)
print(f"[egc] sparse-Adam affected elements per applied event (D17, OC-8 rates "
      f"6mul+4add+1div+1nonlinear per element): L1={adam_L1} L2={adam_L2} CE={adam_CE}")

evt_unique = 4 * H * B + 8
print(f"[mem] per-event unique record <= ~{evt_unique} B (+ one full {ring_slot} B slot copy "
      f"only if copy-on-evict ever fires; expected zero); thresholds/histograms/stability < 10 KB (fixed arrays)")

print("ALL ASSERTIONS PASSED")
```
