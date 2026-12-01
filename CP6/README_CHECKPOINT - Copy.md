# Stage 2.6 — BPTT-First Implementation Checkpoint

Created: 2026-11-30, by GLM, at the BPTT-first implementation work unit (owner-approved decisions O-8/O-4/O-5/O-7/O-10/O-12; §G.4 pilot executed after BPTT Gate 0 passed).
Git commit: recoverable from the repository included in this checkpoint — run c9c2d7e7e6c617b5b72ef62000f4f16f8e20a08e inside this directory (the hash is necessarily external to the content it identifies).
Archive name: `stage26_bptt_impl_checkpoint_20261130.zip` (the archive's own SHA-256, size, and file count are reported in the delivery message and are necessarily external to the archive itself).

## Exact project status

- **Spec basis:** v1.3.5 (`04_spec_v1.3.5/stage26_gru_spec_v1.3.5_revised.md`, SHA-256 `d931d3a16a68f1eac46eea347ee5ccdcbc70bc82efdd941d616b9b4e409422f6`) — the narrow adjoint-recursion correction of v1.3.4 produced by this work unit (see below and `04_spec_v1.3.5/CHANGE_LOG_v1.3.4_to_v1.3.5.md`). v1.3.4 and every earlier checkpoint are preserved byte-for-byte inside `05_previous_checkpoint_v1.3.5_preserved/`.
- **Implementation scope (exact):** §A.2 locked GRU cell; §A.3 five heads; §A.4 28 tensors / 231,363 parameters; §B.4 losses and masks (compute-all-mask-after); §C.2–§C.4 adjoint recursion (v1.3.5 corrected (C.5): r ⊙ (U_n^T ḡn), one shared U_n^T matvec; layer-1 input adjoint not computed, v1.3.1); §C.5/§C.5a frozen-leaf TBPTT window/update timeline (D8/D16); D12/D18 Adam (α_t form, lr 1e-3, no clipping); D13 initialization (locked draw order, b_z = +1); D14 discard-and-count; D15 float64 + single-thread BLAS; Copy-64 task, streams, and metrics acc65/acc8/pvalid (Stage 2.5.2 definitions); §E.3 op accounting (all nine categories, OC-1..OC-11). **No EGC code of any kind exists** (no event queues, delayed updates, snapshots, or placeholders) — per §G.5 the pilot requires no EGC implementation and no EGC test results.
- **Specification correction found and made (v1.3.4 → v1.3.5):** the (C.5) n-path carry term applied diag(r) BEFORE U_n^T; the transpose of the verified (C.1) requires it AFTER. Proven numerically (J^T g vs central differences), confirmed by the §F.2 FD harness (errors up to ≈ 1 before, ≤ 3×10⁻⁷ worst after). This was a genuine implementation-blocking contradiction (the §G.5 BPTT Gate 0 FD checks cannot pass with the printed form), so per the owner's instruction the spec was revised minimally and the implementation is built against v1.3.5. §D.3/§D.6/§E.3/§F.8/Appendix B counts updated; verifier re-run (ALL ASSERTIONS PASSED).
- **BPTT Gate 0: PASS.** 30/30 registry entries, `registered == executed == passed == 30`, zero failures, zero refusals, no silent skips (`02_gate0/gate0_report.txt`/`.json`). In-scope registry exactly per §G.5: §F.0.1–5; §F.1; §F.2; F4-MW-1; F6-ISO-1a/2/3; F7-MEM-1a/2/5/6a; F8-OPC-1/3/4/5; F9-CFG-1; F9-DRV-1; F9-AGG-1; F9-AGG-2 (pilot); F9-AGG-3 (pilot). Key evidence: F2-FD-REDUCED 427 entries, 100 % ≤ 10⁻⁶, worst 7.3×10⁻⁹; F2-FD-FULL 2,307 entries, 100 % ≤ 10⁻⁶, worst 3.0×10⁻⁷; sabotage suite (sign flip / dropped term / dropped cross-layer seed) demonstrably fails; diagonal-U_n control passes; §C.6 two-window protocol at T_w = 8 and 16 passes with the truncation diagnostic reported (max |Δ| 4.2×10⁻² and 1.1×10⁻¹, quantifying the omitted cross-boundary sensitivity). The FD reference (`fd_reference260.py`) shares no code with the implementation (import-graph checked) and evaluates the declared objective in 80-bit extended precision so reference noise stays below the 10⁻⁶ verification floor; the implementation under test remains float64 (D15).
- **§G.4 pilot: executed (only after Gate 0 passed).** GRU + BPTT only; seed 1; 120,000 trained tokens (469 windows: 468 full + one partial of 192); T_w = 256 arbitrary tiling; Adam lr 10⁻³, no clipping; training stream PCG64(1001) (120,004 tokens; the last 4 target-only); validation PCG64(12345), fresh zero state per episode; 8 evaluations at the declared cadence (window ends 15,104 … 120,000); all 8 F6-ISO-1a fingerprints unchanged; **zero discarded windows (D14 counters all zero)**; FLOPs consistency OK (aggregator: source hash exact, config identical, run set complete — `03_pilot/aggregator_report.json`).
- **Gate 1 outcome: band G1-B, with a mandatory caveat.** μ3 (mean acc65 over evaluations 6–8) = **0.129948**; evaluations: 0.1254, 0.1125, 0.1367, 0.1367, 0.1238, 0.1234, 0.1367, 0.1297; trend not rising. By the pre-declared §G.5 rule (0.125 < μ3 < 0.5) the band is G1-B. **Caveat, per §G.2's own 0.125-trap analysis:** μ3 exceeds the constant-symbol predictor by only +0.005 — within the ±0.006 noise the old tanh BPTT's 0.127 showed — so this result is **statistically indistinguishable from the constant-predictor regime and is NOT, by itself, evidence of delayed recall**; it is far below the 0.5 clear-recall marker. Diagnostics: pvalid rose to 0.996 (near-total valid-symbol concentration) with acc8 = acc65 throughout — the §G.5 "valid-symbol concentration before any correct recall" pattern, reported as diagnostics, never as success. Training CE per scored position plateaued at ≈ 4.13 nats (ln 65 ≈ 4.17) — the marginal-distribution regime. Per §G.5 the band's action is "proceed to GRU-EGC derivation and implementation per plan; report curves and trend"; the escalation grid (§G.6) is NOT triggered by G1-B.
- **Compute environment:** Linux sandbox (Python 3.12.16, NumPy 2.1.3, 2 vCPU, ~3 GB RAM; details in the run JSON `environment` field). **This is NOT the target laptop: no laptop-performance or offline-feasibility claim is made (§E.5, §G.7).** Measured: training wall-clock 83.9 s (1,430 tokens/s train-only), evaluations 6.8 s — sandbox numbers only.
- **Preservation:** v1.3.5 checkpoint (with the full v1.3.4 → v1.0 chain, restart bundle, and Stage 2.5/2.5.1 archive) embedded byte-identically (`diff -r`-verified against a fresh extraction); all earlier ZIPs remain untouched in place.

## Contents

| Path | What it is |
|---|---|
| `01_implementation/egc_nn260.py` | The implementation module under test (BPTT scope, spec v1.3.5). SHA-256 in `01_implementation/SHA256SUMS`. |
| `01_implementation/fd_reference260.py` | Independent extended-precision FD reference (no shared code; §F.0.3). |
| `01_implementation/test_stage260.py` | Complete BPTT Gate 0 test registry (30 entries) + driver (`--phase gate0 [--only …]`). |
| `01_implementation/run_stage260.py` | §G.4 pilot driver (precondition + gate + source-binding checks; refuses otherwise). |
| `01_implementation/aggregate_stage260.py` | Aggregator: exact hash, config identity, run-set completeness, FLOPs consistency with exclusion. |
| `01_implementation/dev_artifacts/` | Development-time smoke/micro checks (superseded by the registry; kept for the record). |
| `02_gate0/` | Raw BPTT Gate 0 report (text + JSON) exactly as produced by the driver. |
| `03_pilot/` | Raw pilot run JSON (`stage26_pilot_seed1.json`: config, environment, init hash, per-window records, 8 evaluations, growth table, op counters, Gate 1 assessment), summary, aggregator report. |
| `04_spec_v1.3.5/` | The implemented specification (v1.3.5 spec + change log + Appendix B verifier + its output). |
| `05_previous_checkpoint_v1.3.5_preserved/` | Byte-identical copy of the v1.3.5 checkpoint tree (embeds the entire earlier chain). |
| `MANIFEST.sha256` | SHA-256 of every file in this checkpoint except the manifest itself. |

## Known limitations and unresolved issues

1. **Single seed, single run.** The pilot is one seed-1 run (§G.7): no averaging, no generalization claims beyond Copy-64, no claim about EGC-A/VP.
2. **The G1-B margin over the 0.125 trap is thin (+0.005)** — see the caveat above; treat "genuine learning evidence" with the §G.2 skepticism.
3. **No laptop measurement.** All timing is sandbox timing; the 4 GB laptop run is a separate later verification (§E.5).
4. **EGC entirely unimplemented** (by design, per §G.5): the EGC correctness gate (§F.3, F4-SNP-1–3, §F.5, F6-ISO-1b, F7-MEM-1b/3/4/6b, F8-OPC-2, F9-AGG-2/3 at full scope) remains to be implemented and passed before ANY EGC run or the equal-budget comparison; EGC-only open items (O-1, O-2, O-3, O-6, O-9, O-11) remain owner decisions.
5. **Declared implementation choices** (within the spec's declared space, recorded in the run JSON config): validation stream materializes 4 target-only lookahead tokens (mirroring D16) so every scored position has a defined target; evaluation cadence = after the first window end ≥ 15,000·k; stream RNG draw = one `integers(0,8,(n,64))` call per stream; window-loss/metric scalar accumulation treated as OC-10 control (reporting bookkeeping); eval computes one argmax `vec_reduce` per position (§E.3 eval sketch).
6. The spec v1.3.5 (C.5) correction awaits reviewer confirmation (change log §5).

## Next actions

1. Owner relays this checkpoint (README, gate report, pilot summary, run JSON, v1.3.5 change log) to the reviewer.
2. Reviewer confirms the v1.3.5 (C.5) correction and the Gate 0/pilot evidence.
3. Owner decides next steps per the G1-B action: GRU-EGC derivation and implementation planning; the equal-budget comparison additionally requires the EGC correctness gate and the §H standard run set.
4. The 4 GB laptop verification of this exact pipeline remains a separate later work unit (§E.5).
