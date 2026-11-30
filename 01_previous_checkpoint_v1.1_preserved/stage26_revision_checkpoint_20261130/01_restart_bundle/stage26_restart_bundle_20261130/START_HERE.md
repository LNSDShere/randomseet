# START HERE — Project restart bundle

Date: 2026-11-30
Project: Independent learning-system research, Stage 2.6 transition

## Important: a new chat has no prior-chat memory

Do not try to reconstruct the old conversation from memory. Treat this bundle as the portable context. Read the files in this order:

1. `MASTER_PROJECT_CONTEXT.md`
2. `02_current_spec/stage26_gru_spec_v1_original.md`
3. `03_review/STAGE26_REVIEW_CORRECTIONS_REQUIRED.md`
4. `03_review/KNOWN_FILE_INVENTORY_AND_GAPS.md`
5. `04_restart_instructions/GLM_NEW_CHAT_START_PROMPT.md`

## What is actually preserved

- The historical archive `01_project_archive/stage25_project_files_original.zip` is included unchanged. It contains 126 entries from Stage 2.5 and Stage 2.5.1, including source, tests, drivers, aggregators, memos, and run JSONs.
- The actual uploaded Stage 2.6 specification v1 is included unchanged.
- The current review corrections and project-state handoff are provided as text.

## What is not preserved / cannot be claimed

The historical archive has no `egc_nn252.py`, `test_stage252.py`, `run_stage252.py`, or `aggregate_stage252.py` entries. It therefore does not contain the Stage 2.5.2 implementation bundle. Earlier review context records that source was pasted into a prior ChatGPT conversation and inspected there, but the exact complete source files are not in this archive. A prior GLM memo 072 and some Stage 2.5.2 JSON outputs were discussed, but do not confuse those references with the missing full source tree.

Do not fabricate original files. If another directory or backup has them, recover them exactly and record original paths and SHA-256 hashes.

## Current gate

Stage 2.6 remains at **specification review**. No Stage 2.6 implementation or pilot is approved. Do not write experiment code or launch runs until the corrected spec has been reviewed and the project owner has explicitly approved it.
