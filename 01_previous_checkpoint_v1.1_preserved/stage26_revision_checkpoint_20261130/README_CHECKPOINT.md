# Stage 2.6 Revision Checkpoint

Created: 2026-11-30, by GLM, at the specification-review checkpoint of Stage 2.6.
Archive name: `stage26_revision_checkpoint_20261130.zip` (this file is a copy of its contents; the archive's own SHA-256, size, and file count are reported in the delivery message and are necessarily external to the archive itself).

## Project status

- **Stage:** 2.6 — GRU architecture specification review (gate unchanged: no implementation, no pilot).
- **Completed work unit:** revision of `stage26_gru_spec.md` v1.0 → **v1.1** addressing all eight ChatGPT review corrections, per the owner instruction of 2026-11-30.
- **Owner instruction honored:** recovery of the missing Stage 2.5.2 files (`egc_nn252.py`, `test_stage252.py`, `run_stage252.py`, `aggregate_stage252.py`) is abandoned; **no search was performed**; nothing was fabricated; every decision that would have required the Stage 2.5.2 source remains explicitly UNRESOLVED or is declared a NEW choice with UNVERIFIABLE continuity (spec §0.2, §0.4).
- **No experiment code exists; no runs were launched.** The only executed artifact in this work unit is `00_revision/scripts/verify_stage26_counts.py` — the spec's Appendix B arithmetic verifier (constants and index arithmetic only, no learning code). Its full output is at `00_revision/verification/verifier_output.txt` and ends with `ALL ASSERTIONS PASSED`.

## Contents

| Path | What it is |
|---|---|
| `00_revision/stage26_gru_spec_v1.1_revised.md` | **The deliverable.** Complete revised specification, version 1.1, returned for review. |
| `00_revision/CHANGE_LOG_v1.0_to_v1.1.md` | Concise change log mapped to review corrections 1–8, plus additional consistency corrections and the explicit unresolved list. |
| `00_revision/scripts/verify_stage26_counts.py` | Materialized Appendix B verifier (byte-identical to the listing inside the revised spec; SHA-256-checked). |
| `00_revision/verification/verifier_output.txt` | Full output of the verifier run of 2026-11-30. |
| `01_restart_bundle/stage26_restart_bundle_20261130/` | **Verbatim copy** of the authoritative handoff archive `stage26_restart_bundle_20261130/` (START_HERE, master context, original spec v1.0, review corrections, inventory/gaps, restart instructions, checkpoint rule, MANIFEST.sha256, and the unmodified historical archive `01_project_archive/stage25_project_files_original.zip` with 126 Stage 2.5/2.5.1 entries). |
| `02_previous_checkpoint/stage26_recovery_checkpoint_20261130/` | **Verbatim copy** of the previous checkpoint `stage26_recovery_checkpoint_20261130/` (README_RECOVERY, spec copy, three recovery notes, MANIFEST.sha256). The original uploaded archive is preserved unchanged; see the preservation hashes below. |
| `MANIFEST.sha256` | SHA-256 of every file in this archive except the manifest itself. |

## Preservation guarantees (verified byte-for-byte)

- Uploaded `stage26_restart_bundle_20261130.zip` — SHA-256 `14951a5ffb2e7e8402df2e1cbcfa79eec3ea907f7351266efa7c35d8e6b17c74` — copied unmodified into `01_restart_bundle/stage26_restart_bundle_20261130/` (tree identical to the uploaded archive's contents; its inner `MANIFEST.sha256` verifies).
- Uploaded `stage26_recovery_checkpoint_20261130.zip` — SHA-256 `fab5f7aaf1c36e8a6fedea60480270e01e291f92f642832837ad829ba3ea5efd` — copied unmodified into `02_previous_checkpoint/stage26_recovery_checkpoint_20261130/` (tree identical to the uploaded archive's contents; its inner `MANIFEST.sha256` verifies).
- The original spec v1.0 (`01_restart_bundle/stage26_restart_bundle_20261130/02_current_spec/stage26_gru_spec_v1_original.md`) is untouched: SHA-256 `3bc43050771d12dbe39b1e8ddaa18b06534acef6033692de51c7df809256add2`, identical in both prior copies.

## Known gaps (unchanged, by owner decision)

- Stage 2.5.2 source, tests, driver, aggregator, memo, and raw run JSONs: **not present, not searched for (owner instruction of 2026-11-30), not fabricated.** All Stage 2.5.2 continuity questions are marked UNVERIFIABLE in the revised spec (§0.4).
- A complete standalone master-context file (the numbered master §document referenced by the spec) is not part of the bundles; the portable `MASTER_PROJECT_CONTEXT.md` recovery summary is the available authority.

## Next actions

1. Owner relays the revised spec v1.1 and the change log to ChatGPT for independent review.
2. Owner decisions required (spec §G.5 preconditions): approval of the changed BPTT boundary objective (O-8); confirmation of the declared defaults for pilot-critical items O-4, O-5, O-7, O-10, O-12.
3. After approval: EGC-only items (O-1, O-2, O-3, O-6, O-9, O-11) must be settled before EGC implementation and the equal-budget comparison.
4. No implementation code, no test registry, no pilot may start until §G.5's preconditions are met.
