# Stage 2.6 Revision Checkpoint (v1.3.4)

Created: 2026-11-30, by GLM, at the Stage 2.6 specification-review checkpoint, seventh round (narrow sequencing correction).
Archive name: `stage26_revision_v1.3.4_checkpoint_20261130.zip` (this file is a copy of its contents; the archive's own SHA-256, size, and file count are reported in the delivery message and are necessarily external to the archive itself).

## Project status

- **Stage:** 2.6 — GRU architecture specification review (gate unchanged: no implementation, no pilot).
- **Completed work unit:** focused correction of `stage26_gru_spec.md` v1.3.3 → **v1.3.4** — one narrow sequencing correction, nothing else:
  1. **The §G.5 gate-sequencing conflict resolved.** The v1.1 single Gate 0 required **all §F.3–§F.9 suites** to pass before Gate 1 — but §F.3–§F.5 (and parts of §F.7–§F.8) are EGC-specific, and the §G.4/§G.7 first pilot is **GRU + BPTT only**, so the BPTT-only pilot could not pass Gate 0 while EGC remained unimplemented. v1.3.4 splits the correctness requirements into two gates:
     - **BPTT Gate 0** — required before the BPTT-only Copy-64 pilot: §F.0 (infrastructure), §F.1 (forward correctness), §F.2 (BPTT gradient checks), and the BPTT-relevant registry IDs of §F.4/§F.6–§F.9 (evaluation isolation, memory accounting, operation accounting, driver/aggregator integrity).
     - **EGC correctness gate** — required before any EGC experiment or equal-budget comparison: §F.3 (all of S1–S7 + negative controls), the §F.4 EGC snapshot tests (F4-SNP-1…3), §F.5 items 1–9, and the EGC-scoped registry IDs of §F.6–§F.9 (F6-ISO-1b; F7-MEM-1b/3/4/6b; F8-OPC-2; F9-AGG-2/3 at full scope).
  2. **Exact test-to-gate mapping** added to §G.5; explicit registry IDs (26) introduced for every previously mixed group (§F.4, §F.6, §F.7, §F.8, §F.9). **No test is weakened, deleted, or silently skipped** — the complete registry is the union of the two gates; every requirement of §F.0–§F.9 as revised through v1.3.3 is asserted at exactly one gate (F9-AGG-2/3 at both, at declared scopes: pilot run set/rows vs the full §H standard run set/comparison tables).
  3. **The first Gate 1 pilot remains strictly GRU + BPTT only.** §G.4/§G.5/§G.7 now state explicitly that the pilot requires no EGC implementation and no EGC test results; the EGC correctness gate must pass before any EGC run or the equal-budget comparison. Gate 1, its five bands, every threshold and reference, and §G.6 are untouched.
- **Owner instruction honored (unchanged):** Stage 2.5.2 file recovery remains abandoned; **no search was performed**; nothing was fabricated; every decision that would have required the Stage 2.5.2 source remains explicitly UNRESOLVED or is declared a NEW choice with UNVERIFIABLE continuity (spec §0.2, §0.4).
- **No experiment code exists; no runs were launched.** The only executed artifact in this work unit is `00_revision_v1.3.4/scripts/verify_stage26_counts.py` — the spec's Appendix B arithmetic verifier (constants and index arithmetic only, no learning code). It is **byte-identical to v1.3.1's, v1.3.2's, and v1.3.3's** (same SHA-256, `4537019f…a7ca7`; no arithmetic changed, so the verifier needed no update) and was re-run for v1.3.4: the output at `00_revision_v1.3.4/verification/verifier_output.txt` is byte-identical to v1.3.3's and ends with `ALL ASSERTIONS PASSED`. The §F suites (both gates) are test *plans*, not code.
- **Unchanged on purpose:** architecture and equations (§A–§D), benchmark, episode structure, mask, metrics and reference points, seeds and streams, 120,000-token budget, window policy ($T_w = 256$), the declared learning objectives, §D.4 update routing, D17 sparse sets, D18/OC-8 Adam counts, $K_{\min} = 65$ credit-span indexing, the v1.3 EGC-VP design (emission snapshot + span recompute + certified fast path; §E.2a memory bounds), the v1.3.1 §D.10a phase order and layer-1 input-adjoint skip, the v1.3.2 tie-break and §D.2 cautious statement, the v1.3.3 S7 correction, §F.0–§F.5 requirement texts (beyond the ID tags), Gate 1 and its bands, and every UNVERIFIABLE/UNRESOLVED marking.

## Contents

| Path | What it is |
|---|---|
| `00_revision_v1.3.4/stage26_gru_spec_v1.3.4_revised.md` | **The deliverable.** Complete revised specification, version 1.3.4, returned for review. |
| `00_revision_v1.3.4/CHANGE_LOG_v1.3.3_to_v1.3.4.md` | Change log mapped to the correction (problem, the two gates, the exact test-to-gate mapping, the registry-ID table), plus consistency updates, what was checked, what remains untested, and what the revision did not do. |
| `00_revision_v1.3.4/scripts/verify_stage26_counts.py` | Materialized Appendix B verifier — byte-identical to v1.3.1's/v1.3.2's/v1.3.3's and to the listing inside the revised spec (build-time-checked). |
| `00_revision_v1.3.4/verification/verifier_output.txt` | Full output of the verifier re-run of 2026-11-30 (`ALL ASSERTIONS PASSED`; byte-identical to v1.3.3's output). |
| `01_previous_checkpoint_v1.3.3_preserved/stage26_revision_v1.3.3_checkpoint_20261130/` | **Byte-identical copy** of the full previous (v1.3.3) checkpoint tree — its README, v1.3.3 revision files, the preserved v1.3.2 checkpoint (which itself contains the v1.3.1 checkpoint, the v1.3 checkpoint, the v1.2 checkpoint, the v1.1 checkpoint, the restart bundle, and the Stage 2.5/2.5.1 archive), and manifests. The original `stage26_revision_v1.3.3_checkpoint_20261130.zip` (SHA-256 below) is preserved unchanged alongside this archive; see the preservation hashes. |
| `MANIFEST.sha256` | SHA-256 of every file in this archive except the manifest itself. |

## Preservation guarantees (verified byte-for-byte at build time)

- Previous checkpoint archive `stage26_revision_v1.3.3_checkpoint_20261130.zip` — SHA-256 `03cf1ec2fa86d2d85164eca5e23b9b62d2828dbc08b7b7e8b6fb3fa519b963a4` — remains **unchanged**; its extracted tree is directory-identical to the standalone `stage26_revision_v1.3.3_checkpoint_20261130/` directory (`diff -r`-checked at build time), and that tree is copied byte-identically into `01_previous_checkpoint_v1.3.3_preserved/stage26_revision_v1.3.3_checkpoint_20261130/` (tree verified with `diff -r` against a fresh extraction of the archive; its inner `MANIFEST.sha256` verifies).
- Through that preserved tree, the earlier guarantees still hold verbatim: the v1.3.2 checkpoint archive (SHA-256 `f2dd680036fb371155caba5e29e36247f53e57db8bc147989cb53d39adc84ed7`), the v1.3.1 checkpoint archive (SHA-256 `33986c08593c3fccd5e081a24fcf2c832ed8257dc4a17fc1eed07bee420e36ae`), the v1.3 checkpoint archive (SHA-256 `533cd368b4221c6a6f358a75b25a58d685d24a398f2a10422c677ec431aa7d40`), the v1.2 checkpoint archive (SHA-256 `3f019bd69c73a7b9710d8a962859f43fb10726f1f0bdc3dbe405473fdc9e3f91`), the v1.1 checkpoint archive (SHA-256 `f47af4acf8a53bf33780f632338528b216ac66683a8a7001eb083fb544e5ad8c`), the uploaded restart bundle (SHA-256 `14951a5ffb2e7e8402df2e1cbcfa79eec3ea907f7351266efa7c35d8e6b17c74`), the uploaded recovery checkpoint (SHA-256 `fab5f7aaf1c36e8a6fedea60480270e01e291f92f642832837ad829ba3ea5efd`), and the untouched original spec v1.0 (SHA-256 `3bc43050771d12dbe39b1e8ddaa18b06534acef6033692de51c7df809256add2`).
- The v1.3.3 revision files inside the preserved tree (spec v1.3.3, change log v1.3.2→v1.3.3, verifier v1.3.3, verifier output v1.3.3) are untouched: v1.3.4 supersedes them as the review candidate but modifies nothing in the preserved copy.

## Known gaps (unchanged, by owner decision)

- Stage 2.5.2 source, tests, driver, aggregator, memo, and raw run JSONs: **not present, not searched for (owner instruction of 2026-11-30), not fabricated.** All Stage 2.5.2 continuity questions are marked UNVERIFIABLE in the revised spec (§0.4).
- A complete standalone master-context file (the numbered master document referenced by the spec) is not part of the bundles; the portable `MASTER_PROJECT_CONTEXT.md` recovery summary is the available authority.

## Next actions

1. Owner relays the revised spec v1.3.4 and the change log to the reviewer for confirmation that the narrow sequencing correction is complete. No broad specification review is started or requested by this work unit.
2. Owner decisions required before any implementation or run (spec §G.5 preconditions, unchanged): approval of the changed BPTT boundary objective (O-8); confirmation of the declared defaults for pilot-critical items O-4, O-5, O-7, O-10, O-12.
3. After approval and spec sign-off: implementation proceeds **BPTT-first** — `scripts/egc_nn260.py` + `test_stage260.py` need only the BPTT scope for the pilot; BPTT Gate 0 is asserted over its exact in-scope registry (§G.5 mapping table), then Gate 1 (the §G.4 pilot, GRU+BPTT only) is run and interpreted. No EGC implementation is required for any of this.
4. EGC-only items (O-1, O-2, O-3, O-6, O-9, O-11) and the EGC correctness gate must be settled **before any EGC run** and before the equal-budget comparison (§H, §G.5).
