# Master project context — portable handoff

Date: 2026-11-30. This document is a recovery summary for a fresh GLM chat; it is not a substitute for missing source files.

## 1. Project objective and constraints

The long-term objective is to develop a genuinely capable learning system from scratch, ultimately able to run on the project owner's own 4 GB DDR3 CPU-only laptop. Long-term constraints: no cloud dependency, no pretrained models, no external retrieval, no rule-based AI used as a replacement for learning, no Hebbian learning, and no sparse networks. This is a research north star, not an achieved result. Do not claim general intelligence, learning capability, or target-laptop feasibility without evidence.

## 2. Roles and workflow

- Project owner: makes decisions and relays messages between ChatGPT and GLM.
- GLM: implementation/research collaborator.
- ChatGPT: independent technical reviewer, mathematical auditor, and critic of GLM's claims/code.
- GLM does not carry chat memory reliably across new chats. Therefore every new GLM chat must be initialized from a portable checkpoint bundle and every completed work unit must end with a verified ZIP checkpoint.
- Never ask the owner to repeat information that is already in the checkpoint.
- Preserve historical artifacts and negative results. Never silently change seeds, budgets, metrics, benchmark definitions, or configurations.
- Always distinguish: source inspected vs tests executed; mathematical correctness vs implementation correctness; learning signal vs task capability; compute efficiency vs hardware feasibility.
- Never claim tests or experiments were run unless there is actual output proving execution.

## 3. Stage history

### Stage 2.5 original prototype

- NumPy-only CPU implementation, approximately 115,907 parameters.
- Two-layer tanh recurrent model, hidden size 128, token/output dimension 65.
- Systems: EGC-A, EGC-VP (version-pinned readouts), and BPTT with TBPTT + Adam.
- Tasks: next-token prediction (NTP), Shakespeare, and Copy-64.
- Historical defects identified later included: versioned matrices bypassing copy-on-write; incorrect recurrent inputs to L2; CE W2a sign error; float32 norm overflow; Shakespeare vocabulary leakage / policy flaw; operation-counter category errors; eval counted in event statistics; BPTT final-window and boundary-gradient defects; incomplete/double-counted memory; mismatched baselines; and a driver that skipped results without adequate source/config verification.
- Original Stage 2.5 files and results remain in the historical archive. Old performance/efficiency claims are not automatically reliable.

### Stage 2.5.1

- `egc_nn251.py`, `test_stage251.py`, `run_stage251.py`, and `aggregate_stage251.py` are present in the archive.
- A prior report claimed 14/14 tests, but the registry had 17 decorated tests and 3 were silently skipped due to test discovery. Do not treat the old test count as a clean pass.
- Known issues included weak/invalid VersionStore tests, FLOPs double counting, BPTT multi-window carry-gradient sign/stale-weight problems, missing cross-layer target-side gradients, eval included in EGC counters, memory inaccuracies, Shakespeare vocab built from data outside the training prefix, driver skipping without hash/config verification, and Copy task learning largely the valid-symbol class rather than delayed recall.
- Reported indicative results: NTP EGC ~4.34 BPB, BPTT ~4.306 BPB; Shakespeare results were confounded by vocabulary-policy issues; Copy-64 EGC near chance and BPTT around 0.127 acc65, which is close to the 0.125 constant-symbol predictor and does not demonstrate delayed recall.

### Stage 2.5.2 (reported by GLM memo 072; exact source archive gap)

The prior GLM memo reported `egc_nn252.py`, `test_stage252.py`, `run_stage252.py`, and `aggregate_stage252.py`, frozen SHA prefix `d778a4cd93159f37`, 34 tests registered/executed/passed, and 24 equal-budget runs plus 4 diagnostics. The currently supplied `stage25_project_files.zip` does NOT contain those four Stage 2.5.2 files. Treat memo claims and the earlier ChatGPT source audit as historical context, not independently re-verifiable source here.

Reported Stage 2.5.2 decisions/results:
- NTP 100k tokens seeds 1–3; Copy64 120k seeds 1–3; Shakespeare 150k seeds 1–2.
- BPTT boundary correction used emission-time snapshots and cross-layer target-side gradients; declared truncated objective, not full BPTT.
- Shakespeare policy A: train-prefix alphabet 61 + UNK = 62 active classes in 65 output rows; validation tail 4,000; 12 Z characters mapped to UNK; 3,935 scored targets.
- Copy64 metrics: acc65 / acc8 / pvalid. EGC near chance; BPTT partially improved but did not solve delayed recall.
- Reported NTP: BPTT 4.302±.008, EGC-A 4.339±.008, EGC-VP 4.336±.004; all above empirical transition baseline.
- Reported Copy64: BPTT 0.127±.006 acc65; EGC-A 0.016±.005; EGC-VP 0.015±.005. EGC near uniform-65 chance. BPTT's 0.127 is not proof of recall because a constant symbol predictor scores 0.125.
- Reported Shakespeare: BPTT 4.018±.007, EGC-A 4.856±.040, EGC-VP 4.845±.016. Comparability to 2.5.1 is broken by vocabulary-policy differences.
- A previous audit found Shakespeare baseline alignment mismatch (baseline scored 3,999 positions vs model's 3,935); memory-accounting defects (double counting, historical peak included in current total, Python list estimates, BPTT activation estimate double count); and aggregator weaknesses (nonempty hash check instead of exact hash; incomplete run-set and duplicate validation; invalid FLOPs rows could still enter tables).
- A 600k EGC-A Copy64 diagnostic had a different source SHA (`7d16982846dcc7b9`) from frozen Stage2.5.2 SHA; it was not part of the frozen baseline. It showed near-chance performance and severe chain norms. Do not merge it into baseline results.

## 4. Current Stage 2.6 state

The actual file `02_current_spec/stage26_gru_spec_v1_original.md` is Stage 2.6 GRU specification v1.0 dated 2026-11-30. It is explicitly DRAFT. It defines a two-layer 128-hidden GRU, five readouts (V1, V14, V2, V24, C), 231,363 parameters under a joint-bias convention, Copy-64 first, and a proposed BPTT pilot (seed 1, 120k tokens, Tw=256). It says no Stage 2.6 code exists and no runs have launched.

The spec proposes a reset-before candidate:
- r = sigmoid(Wr a + Ur h_prev + br)
- z = sigmoid(Wz a + Uz h_prev + bz), with z=1 retaining the previous state
- n = tanh(Wn a + Un(r ⊙ h_prev) + bn)
- h = (1-z) ⊙ n + z ⊙ h_prev

The parameter count 231,363 is arithmetically correct under its declared tensor list and joint-bias convention; it is shared by BPTT, EGC-A, and EGC-VP. It is not parameter-matched to the old 115,907-param tanh prototype; document this accurately.

## 5. ChatGPT's current review findings — do not treat spec as approved

The review issued mandatory corrections before approval:

1. §D.3 K=1 reset-gate derivatives are wrong: they use `Un[i,i]` diagonal-only terms. For dense `Un`, use `u_r = r ⊙ (1-r) ⊙ h_prev ⊙ (Un.T @ gbar_n)`, then `db_r=u_r`, `dWr=u_r a.T`, `dUr=u_r h_prev.T`. Add FD tests.
2. §D.7 Copy64 credit-span arithmetic appears off by one under the actual mask/target indices. For scored prediction positions t=65…127 whose target x[t+1] is the corresponding content symbol, write position is t−64; inclusive temporal chain has 65 cells. Proposed correction: K_min=65, not 66. Coverage for separation 64: (Tw−64)/Tw, giving 0.5 at Tw=128 and 0.75 at Tw=256. Carefully handle the final answer position t=128, which predicts the next episode's first token and has no corresponding write in the same episode. Show exact indexing; do not alter benchmark/mask.
3. §D.2 claims all activations are frozen, but §D.3 backpropagates through chain activations. Clarify what is frozen (tokens, targets, chain-floor state, recorded forward values) versus what is differentiated. Give EGC-VP a valid emission-time objective. EGC-A must either recompute current-weight forward on the record and define a current-weight scalar objective, or be labelled a stale-record pseudo-gradient unless its exact scalar objective is proved. Do not claim both exact objectives without proof. Rewrite FD plan accordingly.
4. O-8 changes Stage2.5.2's previously declared carry-correction TBPTT to frozen-leaf TBPTT. Recover original Stage2.5.2 equations/source before asserting continuity. Present either a GRU-specific carry-correction derivation + tests, or explicitly identify frozen-leaf as a changed objective requiring project-owner approval. Do not pretend the objectives are equivalent.
5. Specify exact window training timeline: carry-in source, parameter version used for forward, lookahead targets crossing window boundaries, when targets are computed relative to Adam, which state carries into next window after update, and which values are frozen for gradient. “Continuous forward pass” alone is insufficient when parameters update per window.
6. Fix pilot gates: distinguish uniform-65 chance 1/65≈0.015385, 3× chance 0.046154, constant-symbol predictor 0.125, and clear delayed-recall marker 0.5. A result between 0.046154 and 0.125 is above uniform chance but below trivial constant-symbol accuracy; it is not proof of recall. Make outcome categories exhaustive, including not-rising cases.
7. Complete op accounting: include rank1_add, regression and CE losses/reductions, and every declared category; separate dense matrix MACs and vector operations. Replace Appendix B tautological assertion `K >= delay+1 or K < delay+1` with a real approved requirement assertion.
8. Resolve relevant Stage2.5.2 behavior from actual source before locking optimizer parity, aux mask, window alignment, validation state/seed, clipping, etc. Do not guess. Separate pilot-critical BPTT decisions from EGC-only unresolved items.

Full wording is in `03_review/STAGE26_REVIEW_CORRECTIONS_REQUIRED.md`.

## 6. Immediate next actions

1. Start GLM from this bundle, not from an expectation of chat memory.
2. Have GLM inventory accessible files and search for exact Stage2.5.2 source / raw artifacts. Keep every original unchanged; record paths and SHA-256.
3. The included historical archive can be inspected, but it does not currently include Stage2.5.2 source files.
4. If exact Stage2.5.2 source cannot be found, explicitly report that gap. Do not recreate it and call it original. If a decision requires old semantics, either obtain the source or mark an explicit new design choice requiring owner approval.
5. GLM revises the Stage2.6 Markdown only after inventory/source recovery. No implementation or pilot yet.
6. Submit revised complete spec and change log to ChatGPT for independent review.

## 7. Mandatory checkpoint protocol

After every completed work unit, GLM must create a uniquely named ZIP checkpoint in its project download/output directory. Never overwrite prior archives. Each ZIP must include all current source, tests, drivers, aggregators, specs, reports, raw results, logs, notes, environment information, and a SHA-256 manifest. Keep extracted files too. Test ZIP integrity and verify manifest checksums before claiming completion. Report exact path, file count, size, SHA-256, missing files, and project status. Create a checkpoint before changing chats or approaching context limits.
