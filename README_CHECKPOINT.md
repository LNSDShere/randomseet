# Stage 2.6 Revision Checkpoint (v1.3.3)

Created: 2026-11-30, by GLM, at the Stage 2.6 specification-review checkpoint, sixth round (final specification correction).
Archive name: `stage26_revision_v1.3.3_checkpoint_20261130.zip` (this file is a copy of its contents; the archive's own SHA-256, size, and file count are reported in the delivery message and are necessarily external to the archive itself).

## Project status

- **Stage:** 2.6 — GRU architecture specification review (gate unchanged: no implementation, no pilot).
- **Completed work unit:** focused correction of `stage26_gru_spec.md` v1.3.2 → **v1.3.3** — the final specification correction. One narrow correction, nothing else:
  1. **The S7 EGC-A gradient-difference requirement withdrawn (§F.3 S7).** v1.3.2's S7 EGC-A arm required the chained event $e_b$'s gradient to **differ** from the control's — but §D.2 (v1.3.1/v1.3.2) established that two gradients can match even when the parameters changed (flat-segment or cancellation coincidence), so equality is a mathematically legitimate outcome and must not be a failure. v1.3.3 replaces that assertion with three requirements: (i) verify that EGC-A evaluates $e_b$ using the **parameter values after $e_a$ has been applied** (the post-$e_a$ live vector — the next update sees the parameters left by the previous one); (ii) verify that EGC-A **passes the finite-difference check at exactly those parameter values**; (iii) the comparison with the control gradient is **recorded** (run JSON), and equality is **not** a failure — the recorded comparison is evidence, never a gate; the binding assertions are the evaluation-point check and the FD check. **Kept unchanged inside S7:** the tied-application setup, the ledger-order requirement, the exact counter increment (+2), the certificates-before-chain requirement, the **EGC-VP snapshot arm** ($e_b$'s $G$ bit-identical to a one-step-later control), and the paired creation-order-reversal control. §D.2, §D.2a, and §D.6 already carry the v1.3.1/v1.3.2 cautious statements and needed no edit.
- **Owner instruction honored (unchanged):** Stage 2.5.2 file recovery remains abandoned; **no search was performed**; nothing was fabricated; every decision that would have required the Stage 2.5.2 source remains explicitly UNRESOLVED or is declared a NEW choice with UNVERIFIABLE continuity (spec §0.2, §0.4).
- **No experiment code exists; no runs were launched.** The only executed artifact in this work unit is `00_revision_v1.3.3/scripts/verify_stage26_counts.py` — the spec's Appendix B arithmetic verifier (constants and index arithmetic only, no learning code). It is **byte-identical to v1.3.1's and v1.3.2's** (same SHA-256, `4537019f…a7ca7`; no arithmetic changed, so the verifier needed no update) and was re-run for v1.3.3: the output at `00_revision_v1.3.3/verification/verifier_output.txt` is byte-identical to v1.3.2's and ends with `ALL ASSERTIONS PASSED`. The §F.3 drift suite (S1–S7) and §F.5 are test *plans*, not code.
- **Unchanged on purpose:** benchmark, episode structure, mask, metrics and reference points, seeds and streams, 120,000-token budget, window policy ($T_w = 256$), the declared learning objectives, §D.4 update routing, D17 sparse sets, D18/OC-8 Adam counts, $K_{\min} = 65$ credit-span indexing, the v1.3 EGC-VP design (emission snapshot + span recompute + certified fast path; §E.2a memory bounds), the v1.3.1 §D.10a phase order and layer-1 input-adjoint skip, the v1.3.2 tie-break and §D.2 cautious statement, the S1–S6 scenarios and §F.5 items 1–9, and every UNVERIFIABLE/UNRESOLVED marking.

## Contents

| Path | What it is |
|---|---|
| `00_revision_v1.3.3/stage26_gru_spec_v1.3.3_revised.md` | **The deliverable.** Complete revised specification, version 1.3.3, returned for review. |
| `00_revision_v1.3.3/CHANGE_LOG_v1.3.2_to_v1.3.3.md` | Change log mapped to the correction, plus consistency updates, what was checked, what remains untested, and what the revision did not do. |
| `00_revision_v1.3.3/scripts/verify_stage26_counts.py` | Materialized Appendix B verifier — byte-identical to v1.3.1's/v1.3.2's and to the listing inside the revised spec (build-time-checked). |
| `00_revision_v1.3.3/verification/verifier_output.txt` | Full output of the verifier re-run of 2026-11-30 (`ALL ASSERTIONS PASSED`; byte-identical to v1.3.2's output). |
| `01_previous_checkpoint_v1.3.2_preserved/stage26_revision_v1.3.2_checkpoint_20261130/` | **Byte-identical copy** of the full previous (v1.3.2) checkpoint tree — its README, v1.3.2 revision files, the preserved v1.3.1 checkpoint (which itself contains the v1.3 checkpoint, the v1.2 checkpoint, the v1.1 checkpoint, the restart bundle, and the Stage 2.5/2.5.1 archive), and manifests. The original `stage26_revision_v1.3.2_checkpoint_20261130.zip` (SHA-256 below) is preserved unchanged alongside this archive; see the preservation hashes. |
| `MANIFEST.sha256` | SHA-256 of every file in this archive except the manifest itself. |

## Preservation guarantees (verified byte-for-byte at build time)

- Previous checkpoint archive `stage26_revision_v1.3.2_checkpoint_20261130.zip` — SHA-256 `f2dd680036fb371155caba5e29e36247f53e57db8bc147989cb53d39adc84ed7` — remains **unchanged**; its full extracted contents are copied byte-identically into `01_previous_checkpoint_v1.3.2_preserved/stage26_revision_v1.3.2_checkpoint_20261130/` (tree verified with `diff -r` against a fresh extraction of the archive; its inner `MANIFEST.sha256` verifies).
- Through that preserved tree, the earlier guarantees still hold verbatim: the v1.3.1 checkpoint archive (SHA-256 `33986c08593c3fccd5e081a24fcf2c832ed8257dc4a17fc1eed07bee420e36ae`), the v1.3 checkpoint archive (SHA-256 `533cd368b4221c6a6f358a75b25a58d685d24a398f2a10422c677ec431aa7d40`), the v1.2 checkpoint archive (SHA-256 `3f019bd69c73a7b9710d8a962859f43fb10726f1f0bdc3dbe405473fdc9e3f91`), the v1.1 checkpoint archive (SHA-256 `f47af4acf8a53bf33780f632338528b216ac66683a8a7001eb083fb544e5ad8c`), the uploaded restart bundle (SHA-256 `14951a5ffb2e7e8402df2e1cbcfa79eec3ea907f7351266efa7c35d8e6b17c74`), the uploaded recovery checkpoint (SHA-256 `fab5f7aaf1c36e8a6fedea60480270e01e291f92f642832837ad829ba3ea5efd`), and the untouched original spec v1.0 (SHA-256 `3bc43050771d12dbe39b1e8ddaa18b06534acef6033692de51c7df809256add2`).
- The v1.3.2 revision files inside the preserved tree (spec v1.3.2, change log v1.3.1→v1.3.2, verifier v1.3.2, verifier output v1.3.2) are untouched: v1.3.3 supersedes them as the review candidate but modifies nothing in the preserved copy.

## Known gaps (unchanged, by owner decision)

- Stage 2.5.2 source, tests, driver, aggregator, memo, and raw run JSONs: **not present, not searched for (owner instruction of 2026-11-30), not fabricated.** All Stage 2.5.2 continuity questions are marked UNVERIFIABLE in the revised spec (§0.4).
- A complete standalone master-context file (the numbered master document referenced by the spec) is not part of the bundles; the portable `MASTER_PROJECT_CONTEXT.md` recovery summary is the available authority.

## Next actions

1. Owner relays the revised spec v1.3.3 and the change log to the reviewer for confirmation that the final specification correction is complete. Per the work-unit instruction this is the **final specification correction** — no further broad redesign or review round is requested or planned; only explicit project-owner decisions below remain.
2. Owner decisions required (spec §G.5 preconditions, unchanged): approval of the changed BPTT boundary objective (O-8); confirmation of the declared defaults for pilot-critical items O-4, O-5, O-7, O-10, O-12.
3. After approval: EGC-only items (O-1, O-2, O-3, O-6, O-9, O-11) must be settled before EGC implementation and the equal-budget comparison.
4. No implementation code, no test registry, no pilot may start until §G.5's preconditions are met.
