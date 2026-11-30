# Stage 2.6 Revision Checkpoint (v1.2)

Created: 2026-11-30, by GLM, at the Stage 2.6 specification-review checkpoint, second round.
Archive name: `stage26_revision_v1.2_checkpoint_20261130.zip` (this file is a copy of its contents; the archive's own SHA-256, size, and file count are reported in the delivery message and are necessarily external to the archive itself).

## Project status

- **Stage:** 2.6 — GRU architecture specification review (gate unchanged: no implementation, no pilot).
- **Completed work unit:** revision of `stage26_gru_spec.md` v1.1 → **v1.2**. The follow-up review of the actual v1.1 files (from GitHub) confirmed the eight original review corrections substantially addressed and requested five residual corrections; all five are addressed in v1.2:
  1. VP memory bounds rebuilt from the three per-queue caps of 32 and the channel-specific pin subsets (4/10/10 stores; no event pins all 14) — new §E.2a, cap-based bound 96,534,528 B = 92.06 MiB, per-store worst-case table, deadline-aware 73.05 MiB refinement;
  2. EGC per-event costs completed (head adjoint matvec + head-gradient outer product + accumulation; EGC-A's additional forward head computation incl. the CE softmax);
  3. the 65 CE backward mask multiplications counted under compute-all-mask-after (per-token ew_mul 5,134 → 5,199; MAC-equivalent headline unchanged at 723,200/token);
  4. exact Adam update equation declared (new locked decision D18; α_t form, elementwise equal to Kingma–Ba Algorithm 1) with recalculated per-element counts (6 ew_mul + 4 ew_add + 1 div + 1 nonlinear) and the OC-9 fix (one vec_reduce per tensor, 28/window);
  5. the five head outputs documented as explicit EGC step-record fields (slot 9,218 → 12,826 B; ring bytes reconciled; BPTT per-step total 14,874 B unchanged).
- **Owner instruction honored (unchanged):** recovery of the missing Stage 2.5.2 files remains abandoned; **no search was performed**; nothing was fabricated; every decision that would have required the Stage 2.5.2 source remains explicitly UNRESOLVED or is declared a NEW choice with UNVERIFIABLE continuity (spec §0.2, §0.4).
- **No experiment code exists; no runs were launched.** The only executed artifact in this work unit is `00_revision_v1.2/scripts/verify_stage26_counts.py` — the spec's Appendix B arithmetic verifier (constants and index arithmetic only, no learning code). Its full output is at `00_revision_v1.2/verification/verifier_output.txt` and ends with `ALL ASSERTIONS PASSED`.
- **Unchanged on purpose:** benchmark, episode structure, mask, metrics and reference points, seeds and streams, 120,000-token budget, window policy (T_w = 256), learning objectives, K_min = 65 credit-span indexing, and every UNVERIFIABLE/UNRESOLVED marking.

## Contents

| Path | What it is |
|---|---|
| `00_revision_v1.2/stage26_gru_spec_v1.2_revised.md` | **The deliverable.** Complete revised specification, version 1.2, returned for review. |
| `00_revision_v1.2/CHANGE_LOG_v1.1_to_v1.2.md` | Concise change log mapped to the five residual corrections, plus consistency updates, the unresolved list, and the verifier byte-identity record. |
| `00_revision_v1.2/scripts/verify_stage26_counts.py` | Materialized Appendix B verifier, v1.2 (byte-identical to the listing inside the revised spec; SHA-256 `69929a1988df7a0e1fc8bc0dba7ed6411397b59a29ffddbf2f93ecfbe4908ee0`). |
| `00_revision_v1.2/verification/verifier_output.txt` | Full output of the verifier run of 2026-11-30. |
| `01_previous_checkpoint_v1.1_preserved/stage26_revision_checkpoint_20261130/` | **Byte-identical copy** of the full previous (v1.1) checkpoint tree — its README, v1.1 revision files, the complete restart bundle (including the historical Stage 2.5/2.5.1 archive), and the recovery checkpoint. The original `download/stage26_revision_checkpoint_20261130.zip` is preserved unchanged; see the preservation hashes below. |
| `MANIFEST.sha256` | SHA-256 of every file in this archive except the manifest itself. |

## Preservation guarantees (verified byte-for-byte at build time)

- Previous checkpoint archive `stage26_revision_checkpoint_20261130.zip` — SHA-256 `f47af4acf8a53bf33780f632338528b216ac66683a8a7001eb083fb544e5ad8c` — remains **unchanged** in the project `download/` directory; its full extracted contents are copied byte-identically into `01_previous_checkpoint_v1.1_preserved/stage26_revision_checkpoint_20261130/` (tree verified with `diff -r` against a fresh extraction of the archive; its inner `MANIFEST.sha256` verifies).
- Through that preserved tree, the earlier guarantees still hold verbatim: the uploaded restart bundle (SHA-256 `14951a5ffb2e7e8402df2e1cbcfa79eec3ea907f7351266efa7c35d8e6b17c74`) and the uploaded recovery checkpoint (SHA-256 `fab5f7aaf1c36e8a6fedea60480270e01e291f92f642832837ad829ba3ea5efd`), and the untouched original spec v1.0 (SHA-256 `3bc43050771d12dbe39b1e8ddaa18b06534acef6033692de51c7df809256add2`).
- The v1.1 revision files inside the preserved tree (spec v1.1, change log v1.0→v1.1, verifier v1.1, verifier output v1.1) are untouched: v1.2 supersedes them as the review candidate but modifies nothing in the preserved copy.

## Known gaps (unchanged, by owner decision)

- Stage 2.5.2 source, tests, driver, aggregator, memo, and raw run JSONs: **not present, not searched for (owner instruction of 2026-11-30), not fabricated.** All Stage 2.5.2 continuity questions are marked UNVERIFIABLE in the revised spec (§0.4).
- A complete standalone master-context file (the numbered master §document referenced by the spec) is not part of the bundles; the portable `MASTER_PROJECT_CONTEXT.md` recovery summary is the available authority.

## Next actions

1. Owner relays the revised spec v1.2 and the change log to the reviewer (ChatGPT) for the next independent review round.
2. Owner decisions required (spec §G.5 preconditions, unchanged): approval of the changed BPTT boundary objective (O-8); confirmation of the declared defaults for pilot-critical items O-4, O-5, O-7, O-10, O-12.
3. After approval: EGC-only items (O-1, O-2, O-3, O-6, O-9, O-11) must be settled before EGC implementation and the equal-budget comparison.
4. No implementation code, no test registry, no pilot may start until §G.5's preconditions are met.
