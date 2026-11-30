# Stage 2.6 specification — change log, v1.3.2 → v1.3.3

Date: 2026-11-30. Scope: `stage26_gru_spec.md` revised from v1.3.2 to v1.3.3 — the final specification correction. One narrow correction and nothing else: §F.3 S7's EGC-A arm no longer requires the tied-case gradient to differ from the control's; it is replaced by an evaluation-point requirement, an exact-parameter finite-difference requirement, and a recorded (non-failing) comparison. **No arithmetic change**: every operation total, memory bound, count, and closed form in the spec is bit-for-bit the v1.3.2 value; the Appendix B verifier is byte-identical to v1.3.1's/v1.3.2's (same SHA-256, `4537019ffa9b87510d52cf588e8f08ad6820bd6871836925bb51c3d9c54a7ca7`) and was re-run for v1.3.3 with byte-identical output ending `ALL ASSERTIONS PASSED`. Constraints honored unchanged: no model redesign, no benchmark/mask/metric/seed/budget change, no change to any declared learning objective, no change to the v1.3 EGC-VP mechanism, the v1.3.1 §D.10a phase order, the v1.3.2 tie-break, or the v1.3.2 §D.2 cautious statement; no implementation code written, no experiment run. The only executed artifact is the arithmetic verifier of Appendix B (constants and index arithmetic only). This is the final specification correction; no further broad redesign or review round is requested.

## 1. The correction

### Correction — the S7 EGC-A gradient-difference requirement withdrawn (§F.3 S7)

v1.3.2's S7 ("tied application times") ended its EGC-A arm with an over-strict assertion: the chained event $e_b$'s gradient "**must differ** from the control's $e_b$ gradient accordingly". That treats a gradient **equality** as a failure — but §D.2 (v1.3.1/v1.3.2) established exactly the opposite: the difference between the two gradients can be **zero even when the parameters changed** (a flat surrogate segment along the displacement, or sign cancellation along the segment integrating to zero), and a zero difference is recorded as such and is never evidence of no drift. Requiring a nonzero difference would make the test fail on a mathematically legitimate outcome. v1.3.3 removes that requirement and replaces it with:

1. **Evaluation point.** Verify that EGC-A evaluates event $e_b$ using the **parameter values after $e_a$ has been applied** (the post-$e_a$ live vector — the next update sees the parameters left by the previous one, §D.10a/§D.10/D20).
2. **Exact-parameter finite-difference check.** Verify that EGC-A **passes the finite-difference check at exactly those parameter values** — the same values at which the chain ran (§F.3's "A check" protocol).
3. **Recorded comparison, equality not a failure.** The comparison with the control's $e_b$ gradient is **recorded** (run JSON), but equality is **not** a failure: two gradients can match even when the parameters changed, as §D.2 explains (flat-segment or cancellation coincidence). The recorded comparison is evidence, never a gate; the binding assertions are the evaluation-point check and the FD check.

The S7 header is retitled "v1.3.2; EGC-A arm corrected v1.3.3". **Kept unchanged inside S7** (per the work-unit instruction): the tied-application setup (equal $t_{\text{app}}$, distinct unique IDs, $\text{id}(e_a) < \text{id}(e_b)$), the ledger-order requirement within phase 2 (both applications before phase 3), the exact global-counter increment (+2 across the phase, one Adam step per applied event, D17), the certificate-before-chain requirement with both certificates passing in the clean setup, the **EGC-VP snapshot arm** ($e_b$'s $G$ bit-identical to a control run with $e_a$ due one step later — the creation snapshot fixes the evaluation point), and the paired creation-order-reversal control that must reverse the ledger order (the order follows ascending event ID, not channel priority, queue membership, or insertion order).

Consistency of the new wording with the rest of the spec (checked, no edit needed): §D.2 already states that a zero difference under drift is possible, recorded as such (§F.3 S4), and never evidence of no drift — with the finite-difference checks and the update-counter certificate as the binding correctness assertions; §D.6's runtime-comparison sentence already says a zero difference is "recorded as such and is never evidence of no drift"; §F.3 S4/S5 already carry the v1.3.2 softening "(generally expected, not guaranteed — §D.2)". The historical-weight bullet's "EGC-A's is generally expected to differ from both" is likewise already a v1.3.2-softened expectation statement with the FD checks named as binding — it is a different test (historical-weight usage), not S7, and is untouched.

## 2. Consistency updates (beyond the correction)

1. **Header and status:** version 1.3.3; status row rewritten ("final specification correction", the replacement enumerated, verifier byte-identity stated); revision-inputs row leads with v1.3.2 and the final-correction instruction; the "How to read" marker sentence now flags "v1.3.3" sections and lists `CHANGE_LOG_v1.3.2_to_v1.3.3.md`.
2. **§0.2:** "Resolved in v1.3.3" appended (the withdrawn S7 gradient-difference requirement and its three-part replacement, with section pointers).
3. **§F.3 section header:** the version-history line gains "v1.3.3 — S7 gradient-comparison recording".
4. **Appendix B intro:** one sentence added recording that v1.3.3 changes nothing arithmetically and the verifier below remains byte-identical (re-run, `ALL ASSERTIONS PASSED`). The embedded listing itself is untouched and verified byte-identical to the executed script at build time (29,936 chars).
5. Unchanged on purpose: benchmark, episode structure, mask (B.5), metrics and references (§G.2), seeds and streams (D13, D15, D16), budget (120,000 tokens), window policy ($T_w = 256$), learning objectives (§C.5 BPTT window objective; §D.2 surrogate scalar), §D.4 update routing, D17 sparse sets, D18/OC-8 Adam counts, OC-1…OC-11 conventions, $K_{\min} = 65$ and the credit-span indexing, the v1.3 EGC-VP design (D11/D19, §D.2a, §D.6, §E.2a — memory bounds unchanged), the v1.3.1 §D.10a phase order and layer-1 input-adjoint skip, the v1.3.2 tie-break (§D.10, §D.10a, D20, §F.5 item 9), the S1–S6 scenarios, §F.5 items 1–9, the §D.2 cautious statement and §D.2a Proposition 1 exactly as v1.3.2 left them, and every UNVERIFIABLE/UNRESOLVED marking of §0.2–§0.4.

## 3. What was checked

- The verifier (`scripts/verify_stage26_counts.py`) is **byte-identical** to v1.3.1's and v1.3.2's (SHA-256 `4537019ffa9b87510d52cf588e8f08ad6820bd6871836925bb51c3d9c54a7ca7` in all three) — no arithmetic change to verify. It was nevertheless re-run for v1.3.3: output ends `ALL ASSERTIONS PASSED` and is **byte-identical** to v1.3.2's saved output (`diff`-checked).
- The Appendix B embedded listing in the v1.3.3 spec is byte-identical to the executed script (build-time check, 29,936 chars).
- Full diff of v1.3.2 → v1.3.3 spec: exactly the eight intended edits (Document row; Status row; Revision inputs row; "How to read" marker sentence; §0.2 "Resolved in v1.3.3" clause; §F.3 section header; S7 header + EGC-A arm replacement; Appendix B intro sentence). No other line changed.
- Sweep for live "must differ" residue in S7: none — the only remaining "differ" language near S7 is provenance (the §0.2 clause quoting what v1.3.3 replaced) or belongs to other tests already softened in v1.3.2 (§F.3 S4/S5, historical-weight bullet), which the instruction said to leave unchanged.
- Preservation: the v1.3.2 checkpoint archive (`stage26_revision_v1.3.2_checkpoint_20261130.zip`, SHA-256 `f2dd680036fb371155caba5e29e36247f53e57db8bc147989cb53d39adc84ed7`) is untouched; its full extracted contents are copied byte-identically into this archive's `01_previous_checkpoint_v1.3.2_preserved/` tree (`diff -r`-verified against a fresh extraction; the inner `MANIFEST.sha256` files verify). Through that tree, v1.3.1, v1.3, v1.2, v1.1, the restart bundle, and the recovery checkpoint remain preserved byte-for-byte as before.

## 4. What remains untested

- Everything implementation-level: the entire §F test plan (including the corrected S7) is a specification-level test definition — no test code exists, no test was executed, and no implementation can fail or pass anything yet.
- All operation totals remain **declared accounting, not measurements**: no run has been executed, so no measured op counts, wall-clock, memory, event rate, certificate-outcome rate, or fast-path hit rate exist.
- The §E.2/§E.2a memory bounds remain upper-bound estimates; the 4 GB laptop constraint remains unmeasured (master §2.10).
- The S7 comparison recording format (which run-JSON field carries the recorded control comparison) is an implementation detail left to the test registry; the spec fixes only that the comparison is recorded and non-gating.
- Whether `event_id` assignment is monotone in creation time remains an implementation detail not pinned by the spec (as in v1.3.2); the S7 order-source control is written so it validates the declared rule regardless of that choice.

## 5. What this revision did not do

- No Stage 2.6 implementation code (`egc_nn260.py`, tests, driver, aggregator) was created or modified; the §F suites (including S7) are test *plans*, not code.
- No experiment was run, no pilot launched, no learning-capability claim made.
- No change to the model design, benchmark, scores/references, seeds, learning goals, or training budget; no change to any Stage 2.5.2-related UNVERIFIABLE/UNRESOLVED marking; no Stage 2.5.2 file was searched for.
- v1.3.2 and all earlier checkpoints were not modified — byte-for-byte preserved (verified at build time).

## 6. Deliverables of this work unit

1. `stage26_gru_spec_v1.3.3_revised.md` — the complete revised specification (the review candidate).
2. `CHANGE_LOG_v1.3.2_to_v1.3.3.md` — this document.
3. `scripts/verify_stage26_counts.py` — the Appendix B verifier, byte-identical to v1.3.1's/v1.3.2's (unchanged by design; re-run for v1.3.3).
4. `verification/verifier_output.txt` — full verifier output of the 2026-11-30 re-run (byte-identical to v1.3.2's; `ALL ASSERTIONS PASSED`).
5. A new checkpoint ZIP (`stage26_revision_v1.3.3_checkpoint_20261130.zip`) containing the above, the manifest, and the README, with the complete v1.3.2 checkpoint preserved byte-identically inside it (see `README_CHECKPOINT.md` in the archive).
