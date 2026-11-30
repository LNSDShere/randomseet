# Instructions to GLM — Recover Existing Project Files Before Rebuilding Anything

STOP implementation, experiments, and spec rewriting temporarily.

The project workspace may have lost files, but do not assume they are permanently gone. Search for existing copies first.

## 1. Search likely locations

Search the complete project tree, download/output directories, home directory, and any mounted/shared workspace for:

- `egc_nn252.py`
- `test_stage252.py`
- `run_stage252.py`
- `aggregate_stage252.py`
- `stage26_gru_spec.md`
- `stage26_gru_spec.pdf`
- `verify_stage26_counts.py`
- Stage 2.5.2 memo, JSON results, logs, and ZIP archives
- Any earlier checkpoint or project archive

Also search for likely variants with `stage252`, `stage2.5.2`, `egc_nn`, `copy64`, and `checkpoint` in filenames.

## 2. Preserve found copies without modifying them

For every candidate:
- Record its exact original path, file size, modification time, and SHA-256.
- Copy it byte-for-byte into a new recovery directory.
- Do not overwrite, rename in place, edit, or normalize the original.
- Keep multiple versions separately and identify them by hash.
- For archives, preserve the original archive and also extract a copy into a separate directory.

## 3. Report missing artifacts precisely

If an artifact cannot be found, list:
- The exact filename or artifact class.
- Which directories/search scopes were searched.
- Whether any partial, duplicate, or differently named candidate was found.
- Whether the file may exist in a previous GLM chat, a previous workspace/session, or the user's local downloads.

Do not state “does not exist” merely because it is absent from the current working directory.

## 4. Do not fabricate provenance

Do not recreate an old source file from memory and call it the original. Do not invent missing run JSON, logs, hashes, or test outcomes. If reconstruction later becomes necessary, label it `reconstructed`, give it a new filename, and document every assumption. Keep it separate from historical results.

## 5. Create a verified recovery checkpoint ZIP

After recovery search, create a new uniquely named ZIP containing:
- All recovered original project files and prior archives.
- The exact current Stage 2.6 specification.
- A recovery inventory with source paths, sizes, timestamps, and SHA-256 hashes.
- A `MISSING_FILES.md` with unsuccessful search results.
- A README stating the current stage, last completed work, unresolved decisions, and next action.
- A SHA-256 manifest.

Do not overwrite any older checkpoint. Verify the archive can be listed and extracted, and compare extracted-file hashes to the manifest.

## 6. Return to ChatGPT

Provide:
1. The checkpoint ZIP.
2. The inventory and missing-file report.
3. Exact search scopes checked.
4. Any recovered original Stage 2.5.2 sources.
5. Confirmation that no code or experiment was run during recovery.

Wait for the technical review before resuming implementation.
