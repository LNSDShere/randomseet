# Stage 2.6 Emergency Recovery Checkpoint

Created: 2026-11-30
Status: RECOVERY SNAPSHOT — incomplete by design; do not mistake this for a complete project backup.

## What is preserved here

- `available_files/stage26_gru_spec.md`: the exact Stage 2.6 GRU architecture specification uploaded into the ChatGPT conversation (version 1.0, dated 2026-11-30; 931 lines).
- `recovery_notes/PROJECT_STATE.md`: the known project state and historical audit summary available in this conversation.
- `recovery_notes/GLM_RECOVERY_INSTRUCTIONS.md`: instructions to locate and preserve any remaining files without recreating missing originals.
- `recovery_notes/REVIEW_CORRECTIONS.md`: the outstanding corrections requested for Stage 2.6 spec v1.
- `MANIFEST.sha256`: SHA-256 checksums for the files in this archive, excluding the manifest itself.

## Important limitation

This archive does NOT contain the Stage 2.5.2 source tree, Stage 2.5.2 test/driver/aggregator files, raw run JSON, or a complete authoritative master-context file. Those files were not available as files in the current GLM environment or current uploaded-file set when this recovery snapshot was created. Do not claim they are backed up here.

The conversation contains historical project notes and a record of a prior source-level review, but those notes are not substitutes for the original source files. Do not silently recreate missing historical artifacts and label them original.

## Immediate rule

Pause implementation and experiments. Search for original files and prior archives first. Preserve every recovered copy under a new, uniquely named checkpoint directory, and record its original path and SHA-256. Do not overwrite this checkpoint.
