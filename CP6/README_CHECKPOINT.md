# Stage 2.6 Revision Checkpoint (v1.3.5)

Created: 2026-11-30, by GLM, at the BPTT-first implementation work unit (adjoint-recursion correction of the specification).
Archive name: `stage26_revision_v1.3.5_checkpoint_20261130.zip` (this file is a copy of its contents; the archive's own SHA-256, size, and file count are reported in the delivery message and are necessarily external to the archive itself).

## Project status

- **Stage:** 2.6 — one narrow specification correction produced by the BPTT-first implementation work unit; the BPTT implementation, BPTT Gate 0, and the §G.4 pilot follow in a separate checkpoint built against v1.3.5.
- **What was found and fixed.** The implementation's finite-difference gradient checks (independent extended-precision reference forward, reduced fast config) exposed systematic errors on the z/n-gate paths — up to ≈ 1 relative error against the declared window objective, while head gradients and one-step windows matched to ≤ 10⁻⁶. Bisection isolated the defect to **§C.2 (C.5)**: the printed n-path carry term $U_n^T(r_t \odot \bar g^{n}_t)$ applies $\mathrm{diag}(r_t)$ **before** the $U_n^T$ product, but the transpose of the (elementwise-verified) one-step Jacobian (C.1) requires it **after** — the carried contribution is $r_t \odot (U_n^T \bar g^{n}_t)$. The printed form is wrong whenever $U_n$ has off-diagonal mass, and the §G.5 BPTT Gate 0 checks (FD against the declared objective) cannot pass with it — a genuine implementation-blocking contradiction, so per the owner's instruction the specification was revised (v1.3.4 → **v1.3.5**), minimally:
  1. (C.5) corrected + a derivation/evidence note in §C.2;
  2. the corrected form shares the single $U_n^T \bar g^{n}$ matvec per layer step between (C.4) and the carry term, so the per-layer-step backward costs $3H^2$ mm_mac (not $4H^2$): §D.3, §D.6, §E.3, §F.8-OPC-1/2 and the Appendix B verifier carry the corrected counts (layer-1 backward 65,536 → 49,152; layer 2 114,688 → 98,304; per-token mm_mac 468,096 → 435,328; MAC-equivalents 698,240 → 665,472; 120k-run $8.37888 \times 10^{10}$ → $7.98566 \times 10^{10}$; extension share 0.166 % → 0.174 %; EGC chain steps 139,648 / 352,640 → 123,264 / 319,872; VP per-event certified fast path 13,422,848 / 33,886,208 / 33,870,080 → 11,849,984 / 30,740,480 / 30,724,352; recompute = A 20,545,920 / 50,454,528 / 50,430,336 → 18,973,056 / 47,308,800 / 47,284,608);
  3. §0.2 carries the "Resolved in v1.3.5" note; the Appendix B preamble documents the verifier update.
- **Verifier:** the updated Appendix B verifier was materialized from the spec listing (build-time equality-checked) and re-run — output at `00_revision_v1.3.5/verification/verifier_output.txt`, ending `ALL ASSERTIONS PASSED`.
- **Unchanged on purpose (verified):** §A architecture and all equations except (C.5); the declared objectives; the Copy-64 benchmark, episode structure, mask, metrics and reference points; seeds and streams; the 120,000-token budget; $T_w = 256$; λ_aux; the optimizer equation and rates (D12/D18); D13–D20; the EGC machinery (§D) incl. §D.10a; the VP snapshot design and bounds (§E.2a); all elementwise/rank-1/Adam/grad-norm/eval op counts; the parameter count 231,363; the gate split and exact test-to-gate mapping (§G.5, v1.3.4); Gate 1 and its five bands; §G.6; §H; every UNVERIFIABLE/UNRESOLVED marking. **No test was weakened, deleted, or skipped.**
- **No experiment code, no training, no runs in this checkpoint.** The only executed artifact is the Appendix B arithmetic verifier (constants and index arithmetic only).

## Contents

| Path | What it is |
|---|---|
| `00_revision_v1.3.5/stage26_gru_spec_v1.3.5_revised.md` | **The deliverable.** Complete revised specification, version 1.3.5. SHA-256 `d931d3a16a68f1eac46eea347ee5ccdcbc70bc82efdd941d616b9b4e409422f6`. |
| `00_revision_v1.3.5/CHANGE_LOG_v1.3.4_to_v1.3.5.md` | Change log: problem and root cause, the numerical evidence, the corrected (C.5), the full before/after count table, what was checked, what the revision did not do. |
| `00_revision_v1.3.5/scripts/verify_stage26_counts.py` | Materialized Appendix B verifier — equals the listing inside the revised spec (build-time-checked); updated for the corrected counts. |
| `00_revision_v1.3.5/verification/verifier_output.txt` | Full output of the verifier re-run of 2026-11-30 (`ALL ASSERTIONS PASSED`). |
| `01_previous_checkpoint_v1.3.4_preserved/stage26_revision_v1.3.4_checkpoint_20261130/` | **Byte-identical copy** of the full previous (v1.3.4) checkpoint tree, extracted fresh from its ZIP and `diff -r`-verified; through it, the entire earlier chain (v1.3.3 → … → restart bundle) remains preserved with all inner manifests verifying. The original `stage26_revision_v1.3.4_checkpoint_20261130.zip` (SHA-256 below) is preserved unchanged alongside this archive. |
| `MANIFEST.sha256` | SHA-256 of every file in this archive except the manifest itself. |

## Preservation guarantees (verified byte-for-byte at build time)

- Previous checkpoint archive `stage26_revision_v1.3.4_checkpoint_20261130.zip` — SHA-256 recorded in `MANIFEST.sha256` of this archive's root — remains **unchanged**; its extracted tree is copied byte-identically into `01_previous_checkpoint_v1.3.4_preserved/` (`diff -r`-verified against a fresh extraction of the archive; its inner `MANIFEST.sha256` verifies, as does the standalone extracted tree's).
- Through that preserved tree, all earlier guarantees still hold verbatim (v1.3.3, v1.3.2, v1.3.1, v1.3, v1.2, v1.1, restart bundle, recovery checkpoint, Stage 2.5/2.5.1 archive).
- The v1.3.4 revision files inside the preserved tree (spec v1.3.4, change log v1.3.3→v1.3.4, verifier v1.3.4, verifier output v1.3.4) are untouched: v1.3.5 supersedes v1.3.4 as the review candidate but modifies nothing in the preserved copy.

## Next actions

1. Owner relays spec v1.3.5 and its change log to the reviewer; the (C.5) correction and the updated counts need reviewer confirmation.
2. The BPTT-first implementation work unit continues against v1.3.5: BPTT Gate 0 over its exact in-scope registry (§G.5 mapping), then the §G.4 pilot (GRU+BPTT only, seed 1, 120k tokens). A separate implementation checkpoint preserves the code, tests, raw outputs, and this spec chain.
3. EGC-only items (O-1, O-2, O-3, O-6, O-9, O-11) and the EGC correctness gate remain settled/required before any EGC run (§G.5).
