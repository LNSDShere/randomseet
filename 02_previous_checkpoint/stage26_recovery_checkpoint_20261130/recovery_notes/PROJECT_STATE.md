# Known Project State — Recovery Summary

## Current stage

Stage 2.6 — GRU architecture specification review. The uploaded specification states that it is DRAFT v1.0 and that implementation and experiment runs have not started. The current review gate remains open.

## Available source artifact

- `stage26_gru_spec.md` — available in this checkpoint; the exact uploaded Markdown file is preserved without modification.
- Its Appendix B contains a listing of `verify_stage26_counts.py`, but the separate script file itself has not been supplied as an independent file.

## Missing / not currently accessible as files

- Original Stage 2.5.2 source (`egc_nn252.py`).
- Stage 2.5.2 tests (`test_stage252.py`).
- Stage 2.5.2 runner (`run_stage252.py`).
- Stage 2.5.2 aggregator (`aggregate_stage252.py`).
- Original Stage 2.5.2 memo and complete raw run artifacts.
- Complete master project context as a standalone file.
- GLM's generated PDF and verification script as standalone files.

This is a statement about the files available at checkpoint creation, not proof that no copies exist elsewhere. Search old project directories, download locations, previous GLM workspaces/chats, user-side downloads, and earlier archives.

## Historical Stage 2.5.2 facts from the conversation (summary, not source replacement)

- The Stage 2.5.2 source was previously pasted and reviewed at source level in an earlier conversation; the review did not execute its tests or training runs.
- Historical frozen source SHA prefix reported by GLM: `d778a4cd93159f37`.
- Prior review identified measurement and correctness issues, including memory-accounting double counting, a Shakespeare baseline/evaluation alignment mismatch, invalid release accounting behavior, and mixed vector-dot/matrix-MAC operation accounting.
- A later 600k diagnostic was reported with a different source SHA prefix `7d16982846dcc7b9`; it must not be treated as the frozen Stage 2.5.2 baseline.
- Earlier task results and caveats are summarized in the active conversation context. They must not be presented as newly re-run or independently verified in this recovery step.

## Stage 2.6 v1 review findings already sent to GLM

1. Correct §D.3 K=1 reset-gate derivatives: replace diagonal-only `U_n[i,i]` terms with the full vector `U_n.T @ g_n` formulation.
2. Re-derive Copy-64 write-to-read indexing and chain-span threshold from the exact mask and target indices; the prior review flagged the submitted 66-cell threshold and window coverage calculation as off by one. Explicitly preserve the cross-episode final active position.
3. Resolve the contradiction in §D.2 between “all activations frozen” and differentiating through the chain. Define exactly which values are constants, cached forward values, and differentiable variables. Do not call EGC-A an exact scalar-objective gradient unless established.
4. Resolve O-8: compare frozen-leaf TBPTT with Stage 2.5.2's prior carry-correction objective using original equations/source if recovered. If original source cannot be recovered, label continuity unresolved and request project-owner approval for any changed objective.
5. Specify BPTT forward/update/target timing across windows, because one optimizer step per window conflicts with an undefined “continuous forward pass” description.
6. Make pilot Gate 1 outcomes exhaustive and distinguish above-uniform-chance results from beating the 0.125 constant-symbol baseline.
7. Complete operation-accounting categories and remove the tautological K assertion in Appendix B.
8. Resolve source-dependent legacy choices only from recovered source or explicitly mark them as new decisions; never fabricate historical behavior.

## Current next action

Recover original files or establish that they are genuinely unavailable after a documented search. Then update the Stage 2.6 spec with explicit provenance for every decision. No implementation or pilot authorization until the revised spec is reviewed and approved.
