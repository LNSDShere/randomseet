# Change Log: v1.3.4 → v1.3.5 (adjoint-recursion correction)

Date: 2026-11-30. Author: GLM (BPTT-first implementation work unit).
Scope: **one narrow mathematical correction** — the (C.5) n-path carry-adjoint term — plus the
operation-accounting numbers that follow from it. No architectural, objective, benchmark, mask,
metric, seed, threshold, budget, gate, or pilot-protocol change.

## 1. Problem (found during the BPTT-first implementation work unit)

The implementation's §F.2-style finite-difference checks (reduced fast config, H = 16,
T_w = 16, independent extended-precision reference forward sharing no code with the
implementation) exposed systematic gradient errors concentrated on the z/n-gate paths
(relative errors up to ≈ 1 against the declared window objective, while head gradients and
the one-step-window gradients matched to ≤ 10⁻⁶). Bisection isolated the defect to the
carried-adjoint increment (C.5) and, specifically, to its **n-path term**.

**Root cause.** (C.5) must equal $J_t^T g_t$ for the one-step Jacobian (C.1). The n-path term
of (C.1) — verified numerically element-by-element against finite differences — is

$$\mathrm{diag}(1-z_t)\,\mathrm{diag}(1-n_t^2)\,U_n\,\mathrm{diag}(r_t),$$

whose transpose applies $\mathrm{diag}(r_t)$ **after** $U_n^T$:

$$T_2^T g_t \;=\; \mathrm{diag}(r_t)\,U_n^T\,\mathrm{diag}(1-n_t^2)\,\mathrm{diag}(1-z_t)\,g_t \;=\; r_t \odot \bigl(U_n^T \bar g^{n}_t\bigr).$$

v1.3.4's printed (C.5) wrote $U_n^T(r_t \odot \bar g^{n}_t)$ — $\mathrm{diag}(r_t)$ applied
**before** the matrix product — which is wrong whenever $U_n$ has off-diagonal mass. Note the
internal inconsistency that corroborates the diagnosis: (C.4) already uses the correct form
$\bar g^{r}_t = r_t(1-r_t) \odot h_{t-1} \odot (U_n^T \bar g^{n}_t)$ (matvec applied to
$\bar g^{n}_t$ directly), and §D.3's chain-read-store list names $U^{(\cdot)T}_n$ **once** per
step while §D.3/§E.3 claimed a cost of $4H^2$ (which requires $U_n^T$ twice).

**Evidence.** (i) Element-by-element: $J^{\mathrm{FD}}$ from central differences of the cell
forward equals the four-term (C.1) to ≈ 10⁻¹⁰; (ii) $J^{\mathrm{FD}\,T} g$ equals the corrected
adjoint form and does **not** equal the printed form (illustrative H = 4 instance: corrected
form matches $J^T g$ exactly; printed form differs by O(0.1–0.5) per component); (iii) after the
correction, the full implementation's window gradients match the independent FD reference
(worst relative error 6.4 × 10⁻⁶ over 257 sampled entries including all bias entries, ≥ 99.2 %
of entries ≤ 10⁻⁶) where before the correction they erred by up to ≈ 1.

**Why this is implementation-blocking.** The BPTT Gate 0 requirements (§F.2, F4-MW-1) compare
the implementation's gradients against finite differences **of the declared objective**. With
(C.5) as printed, a faithful implementation must fail those checks; there is no reading of the
printed formula under which both the §F.2 checks and (C.1) hold. The owner's instruction for
this work unit permits a specification revision exactly when such a genuine
implementation-blocking contradiction is found; this is that case. This correction is recorded
as a new checkpoint (v1.3.5) and the implementation is built against it.

## 2. The correction

- **§C.2 (C.5):** the carried-adjoint increment reads
  $\;\partial L/\partial h_{t-1} \,{+}{=}\; z_t \odot g_t \;+\; r_t \odot (U_n^T \bar g^{n}_t)
  \;+\; U_z^T \bar g^{z}_t \;+\; U_r^T \bar g^{r}_t\;$ (was: $U_n^T(r_t \odot \bar g^{n}_t)$).
  A derivation note and the numerical evidence are added to §C.2.
- **Consequence (matvec sharing):** the same $U_n^T \bar g^{n}_t$ product feeds (C.4)'s
  $\bar g^{r}_t$ and the (C.5) carry term, so a per-layer-step backward performs
  **three** transposed matvecs ($U_n^T$, $U_z^T$, $U_r^T$), not four. Per-step elementwise
  counts are unchanged: $r \odot (U_n^T \bar g^{n})$ is the same one `ew_mul` the uncorrected
  form spent on $r \odot \bar g^{n}$; the 3 pairwise carry sums, the 12H `ew_mul`, the 10H/12H
  `ew_add`, and all rank-1 counts are unchanged.

## 3. Numbers updated (all recomputed and re-asserted by the Appendix B verifier)

| Quantity | v1.3.4 | v1.3.5 |
|---|---:|---:|
| Layer-1 backward `mm_mac` per step | 65,536 ($4H^2$) | **49,152 ($3H^2$)** |
| Layer-2 backward `mm_mac` per step | 114,688 | **98,304** |
| Per-token `mm_mac` | 468,096 | **435,328** (fwd 230,144 + bwd 205,184) |
| Per-token MAC-equivalents | 698,240 | **665,472** |
| 120k-run MAC-equivalents | $8.37888 \times 10^{10}$ | **$7.98566 \times 10^{10}$** |
| Extension share of run total | 0.166 % | **0.174 %** |
| EGC chain step, layer-1-only | 139,648 | **123,264** |
| EGC chain step, both layers | 352,640 | **319,872** (mm 147,456 + rank1 172,416) |
| VP certified fast path per event (L1/L2/CE) | 13,422,848 / 33,886,208 / 33,870,080 | **11,849,984 / 30,740,480 / 30,724,352** |
| VP recompute = A per event (L1/L2/CE) | 20,545,920 / 50,454,528 / 50,430,336 | **18,973,056 / 47,308,800 / 47,284,608** |

Sections touched: §0.2 (resolution note), §C.2 (heading, (C.5), derivation note), §C.5a
(extension share), §D.3 (heading; chain-step cost), §D.6 (layer-1 backward count), §E.3
(heading; backward per-layer table; per-token table; run paragraph; EGC chain-step and
per-event paragraphs and tables), §F.8-OPC-1/OPC-2 (closed forms), Appendix B (preamble;
verifier listing — docstring, backward definitions, all affected assertions and prints).
The verifier was materialized from the listing and re-run: **ALL ASSERTIONS PASSED**.
Everything else — including the EGC elementwise per-event totals (123,010 / 270,592 / 270,466
`ew_add`; 7,123,072 / 16,568,320 / 16,560,256 `rank1_add`), the sparse-Adam sets, the step-record
schema, ring sizes, snapshot bounds, parameter count, task math, coverage, reference points,
Gate-1 bands — is unchanged.

## 4. What this revision did **not** do

- No change to §A (architecture), §B (forward/losses/masks), the benchmark, the metrics or
  reference points, the seeds or streams, the 120,000-token budget, $T_w = 256$, λ_aux, the
  optimizer equation or rates, D13–D20, the EGC machinery (§D), the VP snapshot design and
  bounds (§E.2a), the gate split or its exact test-to-gate mapping (§G.5, v1.3.4), Gate 1 or
  its five bands, the escalation grid (§G.6), or §H.
- No test was weakened, deleted, or skipped; the §F.2 tolerances are untouched.
- No implementation code, no training, no runs are part of this checkpoint. The only executed
  artifact is the Appendix B arithmetic verifier (constants and index arithmetic only).

## 5. Preservation

v1.3.4 and every earlier checkpoint remain byte-for-byte unchanged and are embedded in the
v1.3.5 checkpoint tree; the SHA-256 of the superseded v1.3.4 spec
(51cffbe09bd176c67d074d0948cfd93b43b0fcdb9744bfa46c83ff487c5f3c54) is unchanged. The v1.3.5
spec SHA-256 is d931d3a16a68f1eac46eea347ee5ccdcbc70bc82efdd941d616b9b4e409422f6.
