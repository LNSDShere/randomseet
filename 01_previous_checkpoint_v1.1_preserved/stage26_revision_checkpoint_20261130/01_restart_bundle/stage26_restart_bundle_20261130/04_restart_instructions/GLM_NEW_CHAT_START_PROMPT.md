# Copy/paste prompt for a fresh GLM chat

You are joining an existing research project with no access to the old chat memory. The attached ZIP is the authoritative portable handoff for the current stage. Do not ask the user to restate the context.

First read `START_HERE.md`, then `MASTER_PROJECT_CONTEXT.md`, the full original Stage2.6 spec, and all review notes. Also inspect `01_project_archive/stage25_project_files_original.zip` without altering it.

Your current task is **recovery and source inventory only**:

1. Search all project directories and persistent storage that are actually available in this environment for the missing original Stage2.5.2 files (`egc_nn252.py`, `test_stage252.py`, `run_stage252.py`, `aggregate_stage252.py`) and the memo/results backing the Stage2.5.2 claims.
2. Also inventory the historical Stage2.5 / 2.5.1 files already included in the archive. Do not overwrite them.
3. For every found file, record exact original path, size, and SHA-256. Preserve originals unchanged. If duplicates differ, retain all copies and explain the differences.
4. Do not attempt to remember/reconstruct the previous chat. Do not fabricate missing source files. Do not start Stage2.6 implementation. Do not run the pilot.
5. Return an inventory: recovered, already included, missing, and uncertain. State which exact locations were searched.
6. Create a new, uniquely named checkpoint ZIP containing this input bundle plus all recovered original files and a manifest. Never overwrite earlier ZIPs. Verify archive integrity and every manifest checksum. Keep extracted contents.

Once the source inventory is complete, stop and report. The next task will be revising the Stage2.6 spec against the review corrections, with explicit owner decisions for any missing Stage2.5.2 semantics.

Mandatory rule for every later work session: checkpoint ZIP after each completed work unit and before switching chats/context limits. A checkpoint is complete only after the ZIP exists, integrity is tested, and manifest checksums verify. Report exact path, count, size, SHA-256, gaps, and project status.
