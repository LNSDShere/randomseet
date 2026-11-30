# Known file inventory and gaps (based on exact files available in this chat)

## Present and copied into the bundle

- `stage25_project_files.zip` → 126 archive entries, 1,915,622 uncompressed bytes per ZIP directory listing. Includes Stage2.5 original and Stage2.5.1 sources, tests, drivers, aggregators, research memos, run outputs, Tiny Shakespeare corpus.
- `stage26_gru_spec.md` → exact Stage2.6 v1 spec; 76,942 bytes in the mounted uploaded file.
- The previous emergency recovery checkpoint also contained the spec and recovery notes; this new bundle supersedes it by including the historical Stage2.5 archive too.

## Specific Stage2.5.1 artifacts identified in archive

- `egc_nn251.py`
- `test_stage251.py`
- `run_stage251.py`
- `aggregate_stage251.py`
- `stage251_test_report.md`, `stage251_test_report.json`
- `stage251_runs/` JSONs and diagnostics

## Stage2.5.2 files not present in archive listing

- `egc_nn252.py`
- `test_stage252.py`
- `run_stage252.py`
- `aggregate_stage252.py`
- frozen 2.5.2 source SHA prefix reportedly `d778a4cd93159f37`

A previous ChatGPT source audit was based on code pasted into a prior conversation, but the exact source files are not in this ZIP. Do not confuse source previously pasted to a chat with a durable file backup. GLM must search accessible persistent directories/backups; if unavailable, report that they are not recoverable from this bundle.

## Current Stage2.6 artifacts

- Present: `stage26_gru_spec_v1_original.md`.
- Not present: Stage2.6 model code, tests, run driver, aggregator, pilot outputs. Spec itself says implementation has not started.
