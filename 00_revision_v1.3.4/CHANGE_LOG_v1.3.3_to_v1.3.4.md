# Stage 2.6 specification — change log, v1.3.3 → v1.3.4

Date: 2026-11-30. Scope: `stage26_gru_spec.md` revised from v1.3.3 to v1.3.4 — one narrow sequencing correction and nothing else. §G.5's single Gate 0 (which required **all §F.3–§F.9 suites** to pass before Gate 1) is split into **BPTT Gate 0** (required before the BPTT-only Copy-64 pilot) and the **EGC correctness gate** (required before any EGC experiment or equal-budget comparison), with an exact test-to-gate mapping and explicit registry IDs for every previously mixed test group. **No arithmetic change**: every operation total, memory bound, count, and closed form in the spec is bit-for-bit the v1.3.3 value; the Appendix B verifier is byte-identical to v1.3.1's/v1.3.2's/v1.3.3's (same SHA-256, `4537019ffa9b87510d52cf588e8f08ad6820bd6871836925bb51c3d9c54a7ca7`) and was re-run for v1.3.4 with byte-identical output ending `ALL ASSERTIONS PASSED`. Constraints honored unchanged: no architecture, equation, learning-objective, benchmark, mask, metric, seed, threshold, or training-budget change; Gate 1 and its five bands untouched; no test weakened, deleted, or silently skipped; no implementation code written, no experiment run. The only executed artifact is the arithmetic verifier of Appendix B (constants and index arithmetic only). This is a narrow sequencing correction; no broad specification review is started.

## 1. The correction

### The problem: a gate-sequencing conflict

v1.1's Gate 0 paragraph (§G.5) read: "Every registered test passes; … **all §F.3–§F.9 suites green**." But §F.3–§F.5 are EGC-specific (EGC local-derivative checks, EGC snapshot tests, event-lifecycle tests), parts of §F.7–§F.8 cover EGC-only structures, and §G.4/§G.7 define the first pilot as **GRU + BPTT only** ("no EGC system"). A BPTT-only implementation therefore cannot pass Gate 0 while EGC remains unimplemented: the pilot is blocked by tests for a system it does not contain. v1.3.4 resolves this by splitting the correctness requirements into two gates; the pilot now requires only BPTT Gate 0.

### Correction 1 — BPTT Gate 0 (§G.5; required before the BPTT-only Copy-64 pilot)

In-scope registry (exact): §F.0.1–§F.0.5 (test-infrastructure requirements); §F.1 forward correctness (whole); §F.2 BPTT gradient checks (whole); and the BPTT-relevant registry IDs of §F.4/§F.6–§F.9: F4-MW-1 (the §C.6 two-window protocol at two window lengths); F6-ISO-1a, F6-ISO-2, F6-ISO-3 (evaluation isolation over the BPTT state inventory, aliasing regression, fresh-state/eval-tag discipline); F7-MEM-1a, F7-MEM-2, F7-MEM-5, F7-MEM-6a (memory accounting: category registry, historical peaks, RSS, the BPTT growth-table columns); F8-OPC-1, F8-OPC-3, F8-OPC-4, F8-OPC-5 (operation accounting for every §E.3 category the BPTT system exercises, `mm_mac` purity, `vec_dot` = 0, the Appendix-B requirement assertions); F9-CFG-1, F9-DRV-1, F9-AGG-1 (driver/aggregator integrity), F9-AGG-2 and F9-AGG-3 at pilot scope. Requirements: every registered test in scope passes; `registered == executed == passed` over the in-scope registry; no silent skips; §F.2 worst relative error ≤ 10⁻⁴ with ≥ 99% of entries ≤ 10⁻⁶. **The pilot requires no EGC implementation and no EGC test results**: §F.3, §F.5, and the EGC-scoped registry IDs are neither implemented nor executed for the pilot. Must pass before Gate 1 is interpreted at all.

### Correction 2 — EGC correctness gate (§G.5; required before any EGC experiment or equal-budget comparison)

In-scope registry (exact): §F.3 (whole group — every drift scenario S1–S7 and every negative control); F4-SNP-1, F4-SNP-2, F4-SNP-3 (the §F.4 snapshot tests); §F.5 items 1–9 (event lifecycle); F6-ISO-1b (the complete EGC state fingerprint — the full v1.1–v1.3.3 ten-field list); F7-MEM-1b, F7-MEM-3, F7-MEM-4, F7-MEM-6b (snapshot-generation registration, §D.8 stability metadata, reservoirs/rings, the EGC growth-table columns); F8-OPC-2 (the EGC closed forms: per-event head components, EGC forward-head component, VP dual per-event totals, step-record schema/ring, emission-snapshot bound); F9-AGG-2 and F9-AGG-3 re-exercised at full scope (the §H standard run set and the full comparison tables). The §F.0 requirements remain in force for every EGC suite (sabotage sensitivity, §F.0.4, included). No EGC run of any kind — implementation validation, diagnostic, escalation, or the equal-budget comparison — may start before this gate passes.

### Correction 3 — the exact test-to-gate mapping (§G.5)

The mapping table in §G.5 assigns every requirement to its gate. Registry IDs are introduced for every previously mixed group; whole groups that were already single-mechanism (§F.1, §F.2, §F.3, §F.5) map at group level. **The complete registry is the union of the two gates — the split defers EGC-specific tests to the EGC stage; it does not weaken, delete, or silently skip any test.** Every requirement of §F.0–§F.9 as revised through v1.3.3 is asserted at exactly one gate, except F9-AGG-2 and F9-AGG-3, which are asserted at both gates at their declared scopes (pilot run set/rows vs the full §H standard run set/comparison tables).

### Registry IDs introduced for the previously mixed groups (requirement text otherwise preserved)

| Group | IDs introduced | Split performed |
|---|---|---|
| §F.4 | F4-MW-1; F4-SNP-1; F4-SNP-2; F4-SNP-3 | The BPTT two-window-protocol test (F4-MW-1) separated from the three EGC snapshot tests (F4-SNP-1…3). All four bullet texts preserved. |
| §F.6 | F6-ISO-1a; F6-ISO-1b; F6-ISO-2; F6-ISO-3 | The state-fingerprint bullet split by state inventory: 1a covers the BPTT inventory (parameters, optimizer moments, hidden states, streaming statistics); 1b covers the complete EGC inventory — the original ten-field list preserved verbatim across the two IDs. Aliasing regression and fresh-state/eval-tag bullets tagged (2, 3). |
| §F.7 | F7-MEM-1a; F7-MEM-1b; F7-MEM-2; F7-MEM-3; F7-MEM-4; F7-MEM-5; F7-MEM-6a; F7-MEM-6b | Bullet 1 split: 1a = category registry and no-double-counting (BPTT-tracked structures at BPTT Gate 0); 1b = the v1.3 snapshot-generation-table clauses. Bullet 6 (growth checkpoints) split: 6a = model bytes + RSS at the 15,000-token cadence; 6b = the EGC columns (EGC runtime bytes, ring bytes, live-snapshot bytes, certificate outcomes). Every original clause is preserved across the split. |
| §F.8 | F8-OPC-1; F8-OPC-2; F8-OPC-3; F8-OPC-4; F8-OPC-5 | Bullet 1 assigned to 1 (BPTT-side closed forms, phrased as "every §E.3 category the BPTT system exercises"); bullet 2 assigned to 2 (the EGC structures, unchanged). The union still covers **all** §E.3 categories — nothing dropped. Purity, zero-`vec_dot`, and Appendix-B assertion bullets tagged 3, 4, 5. |
| §F.9 | F9-CFG-1; F9-DRV-1; F9-AGG-1; F9-AGG-2; F9-AGG-3 | The aggregator bullet split into its three clauses: source-hash enforcement (1), run-set completeness (2), FLOPs-consistency row exclusion (3); 2 and 3 are declared "both gates, at declared scope". All original clauses preserved. |

Gate 1 (learning signal), its five bands, every threshold, reference, and reporting rule, and §G.6 are **untouched** — the correction changes which tests must pass before the pilot, not what the pilot measures or how its result is read.

## 2. Consistency updates (beyond the correction)

1. **Header and status:** version 1.3.4; status row rewritten ("narrow sequencing correction", the two-gate split and the no-weakening clause stated, verifier byte-identity stated); revision-inputs row leads with v1.3.3 and the sequencing-correction instruction; the "How to read" marker sentence now flags "v1.3.4" sections and lists `CHANGE_LOG_v1.3.3_to_v1.3.4.md`.
2. **§0.2:** "Resolved in v1.3.4" appended (the gate-sequencing conflict and its two-gate resolution, with section pointers).
3. **§F.4/§F.6/§F.7/§F.8/§F.9 headings:** version marker "(v1.3.4 — registry IDs; gate partition per §G.5)" added; bullets tagged with the registry IDs per the table above.
4. **§G.4:** the System bullet now reads "The pilot runs only after the §G.5 implementation preconditions are met **and after BPTT Gate 0 (§G.5, v1.3.4) has passed** — it requires no EGC implementation and no EGC test results (§G.5)"; the Budget bullet's "if the pilot and its correctness gates pass" is now "if the pilot and BPTT Gate 0 pass (the comparison itself additionally requires the EGC correctness gate, §G.5)".
5. **§G.7:** "no EGC system" now carries "— the pilot requires no EGC implementation and produces no EGC test results (§G.5, v1.3.4)"; "the correctness gates held" is now "BPTT Gate 0 held".
6. **§H:** "Equal-budget comparison (after EGC tests pass)" is now "(after the EGC correctness gate of §G.5 passes)".
7. **Appendix A row F:** gains "; gate partition (BPTT Gate 0 vs EGC correctness gate) per §G.5 (v1.3.4)".
8. **Appendix B intro:** one sentence added recording that v1.3.4 changes nothing arithmetically and the verifier below remains byte-identical (re-run, `ALL ASSERTIONS PASSED`). The embedded listing itself is untouched and verified byte-identical to the executed script at build time (29,936 chars).
9. Unchanged on purpose: the §F.0 infrastructure requirements (in force at both gates), §F.1, §F.2 (including its tolerances), §F.3 (all of S1–S7 exactly as v1.3.3 left them), §F.5 items 1–9, the §G.1–§G.3 task/window definitions, Gate 1 and its bands table and reporting rules, §G.6, the architecture (§A), the derivations (§B–§D), the operation totals and memory bounds (§E), D1–D20, every UNVERIFIABLE/UNRESOLVED marking of §0.2–§0.4.

## 3. What was checked

- **Full diff v1.3.3 → v1.3.4:** exactly 15 changed hunks, each enumerated in this log (header rows ×3; §0.2; §F.4 heading + bullets; §F.6 heading + §F.6–§F.8 block; §G.4 System + Budget; §G.5 heading; §G.5 Gate 0 → two gates + mapping; §G.7; §H; Appendix A row F; Appendix B intro). No other line changed.
- **Registry-ID consistency (script-checked):** 26 IDs are defined in the §F bullets (F4-MW-1; F4-SNP-1…3; F6-ISO-1a/1b/2/3; F7-MEM-1a/1b/2/3/4/5/6a/6b; F8-OPC-1…5; F9-CFG-1; F9-DRV-1; F9-AGG-1/2/3); the §G.5 mapping table references exactly those 26 and no others; F9-AGG-2 and F9-AGG-3 appear in both table rows.
- **Residue sweep (script-checked):** "all §F.3–§F.9 suites green" — 0 occurrences; "correctness gates held" — 0; "after EGC tests pass" — 0. The phrase "all §F.3–§F.9" survives only in the three deliberate provenance statements (Status row, §0.2 clause, BPTT Gate 0's supersession note) describing what v1.1 required and what v1.3.4 replaces.
- **No-EGC confirmation:** §G.4 System, §G.5 BPTT Gate 0, and §G.7 each now state explicitly that the pilot requires no EGC implementation and no EGC test results; the BPTT Gate 0 scope contains no EGC-scoped item.
- **Verifier:** `scripts/verify_stage26_counts.py` is byte-identical to v1.3.1's/v1.3.2's/v1.3.3's (SHA-256 `4537019ffa9b87510d52cf588e8f08ad6820bd6871836925bb51c3d9c54a7ca7` in all four) — no arithmetic change to verify. It was nevertheless re-run for v1.3.4: output ends `ALL ASSERTIONS PASSED` and is byte-identical to v1.3.3's saved output (`diff`-checked; SHA-256 `006b5a2248590967dc5d96bfa2bdbc16f6e29127a398ecac86262dbb333b7e27`).
- **Appendix B embedded listing** in the v1.3.4 spec is byte-identical to the executed script (build-time check, 29,936 chars).
- **Preservation:** the v1.3.3 checkpoint archive (`stage26_revision_v1.3.3_checkpoint_20261130.zip`, SHA-256 `03cf1ec2fa86d2d85164eca5e23b9b62d2828dbc08b7b7e8b6fb3fa519b963a4`) is untouched; its extracted tree is directory-identical to the standalone v1.3.3 checkpoint directory (`diff -r`-checked) and is copied byte-identically into this archive's `01_previous_checkpoint_v1.3.3_preserved/` tree (`diff -r`-verified against a fresh extraction; the inner `MANIFEST.sha256` files verify). Through that tree, v1.3.2, v1.3.1, v1.3, v1.2, v1.1, the restart bundle, and the recovery checkpoint remain preserved byte-for-byte as before.

## 4. What remains untested

- Everything implementation-level: the entire §F test plan (both gates) is a specification-level test definition — no test code exists, no registry is instantiated, and no implementation can pass or fail any gate yet.
- **No gate has been passed or failed**: BPTT Gate 0 and the EGC correctness gate are definitions; whether anything satisfies them is unknown until implementation exists.
- All operation totals remain **declared accounting, not measurements**: no run has been executed, so no measured op counts, wall-clock, memory, event rate, certificate-outcome rate, or fast-path hit rate exist.
- The concrete file layout of the test registry (which registry ID lives in which module, and how the runner partitions its report by gate) is an implementation detail left to `scripts/test_stage260.py` per §F.0.1; the spec fixes only the exact ID-to-gate assignment.
- The F9-AGG-2 "expected standard runs" set for BPTT Gate 0 is defined here as the single §G.4 pilot run; the precise JSON schema of a "row" for F9-AGG-3 remains an implementation detail (as in v1.3.3).

## 5. What this revision did not do

- No Stage 2.6 implementation code (`egc_nn260.py`, tests, driver, aggregator) was created or modified; the §F suites are test *plans*, not code.
- No experiment was run, no pilot launched, no learning-capability claim made.
- No change to the architecture, equations, declared learning objectives, benchmark, masks, metrics, reference points, seeds, streams, thresholds (including the Gate 1 bands and the §F.2 tolerances), or the 120,000-token budget; no change to D1–D20; no change to the v1.3 EGC-VP design, the v1.3.1 §D.10a phase order, the v1.3.2 tie-break, or the v1.3.3 S7 correction.
- **No test was weakened, deleted, or silently skipped**: every §F.0–§F.9 requirement as revised through v1.3.3 is asserted at exactly one gate (F9-AGG-2/3 at both, at declared scopes); the only wording adjustments inside test bullets are the registry-ID tags and the two split clauses recorded in §1 of this log.
- v1.3.3 and all earlier checkpoints were not modified — byte-for-byte preserved (verified at build time).

## 6. Deliverables of this work unit

1. `stage26_gru_spec_v1.3.4_revised.md` — the complete revised specification (the review candidate).
2. `CHANGE_LOG_v1.3.3_to_v1.3.4.md` — this document.
3. `scripts/verify_stage26_counts.py` — the Appendix B verifier, byte-identical to v1.3.1's/v1.3.2's/v1.3.3's (unchanged by design; re-run for v1.3.4).
4. `verification/verifier_output.txt` — full verifier output of the 2026-11-30 re-run (byte-identical to v1.3.3's; `ALL ASSERTIONS PASSED`).
5. A new checkpoint ZIP (`stage26_revision_v1.3.4_checkpoint_20261130.zip`) containing the above, the manifest, and the README, with the complete v1.3.3 checkpoint preserved byte-identically inside it (see `README_CHECKPOINT.md` in the archive).
