#!/usr/bin/env python3
"""Stage 2.6 — §G.4 Copy-64 pilot driver (GRU + BPTT only, spec v1.3.5).

Runs the §G.4 pilot ONLY after the §G.5 preconditions are met and BPTT Gate 0
has passed.  The pilot requires NO EGC implementation and NO EGC test results
(§G.5, v1.3.4/v1.3.5).

§G.4 pilot configuration (all owner-approved, 2026-11-30):
  GRU + BPTT only; seed 1; 120,000 trained tokens; T_w = 256 (arbitrary
  tiling, O-4); Adam lr 1e-3, no clipping (D12/D14, O-12); frozen-leaf TBPTT
  (D8, O-8 approved); training stream Generator(PCG64(1001)) materializing
  120,004 tokens (D16); validation Generator(PCG64(12345)), fresh zero state
  per episode (O-5, O-7); 8 evaluations at the declared cadence (after the
  first window end >= 15,000*k); b_z = +1 (D13, O-10); float64, single-thread
  BLAS (D15).

Driver usage:
  python3 run_stage260.py --gate-report outputs/gate0_report.json
                          [--out-dir outputs] [--run-id stage26_pilot_seed1]

The driver refuses to run unless:
  * the gate report exists, its gate is PASS with
    registered == executed == passed and zero refusals,
  * its recorded source hash equals the exact current SHA-256 of
    egc_nn260.py (§F.0.2),
  * its spec version/hash match the implementation's binding,
  * the canonical configuration is unchanged (F9-CFG-1 semantics).
"""

import os

# D15: single-threaded BLAS — must be set before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import math
import platform
import sys
import time

import numpy as np

import egc_nn260 as impl
import aggregate_stage260 as agg

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def check_preconditions(gate_report_path):
    """§G.5 preconditions + BPTT Gate 0 (v1.3.4/v1.3.5) must hold before the
    pilot runs.  Returns (ok, reasons, gate_report)."""
    reasons = []
    rep = None
    if not os.path.exists(gate_report_path):
        reasons.append(f"gate report not found: {gate_report_path}")
        return False, reasons, rep
    with open(gate_report_path) as f:
        rep = json.load(f)
    if rep.get("gate") != "PASS":
        reasons.append(f"gate report gate = {rep.get('gate')} (must be PASS)")
    c = rep.get("counts", {})
    if not (c.get("registered") == c.get("executed") == c.get("passed")
            and c.get("failed", 1) == 0 and c.get("refused", 1) == 0):
        reasons.append(f"gate counts not registered==executed==passed with "
                       f"zero failures/refusals: {c}")
    cur = sha256_file(os.path.join(HERE, "egc_nn260.py"))
    if rep.get("source_sha256") != cur:
        reasons.append("gate report source hash does not match the current "
                       "egc_nn260.py (§F.0.2 exact binding)")
    if rep.get("spec_sha256") != impl.SPEC_SHA256:
        reasons.append("gate report spec hash does not match the "
                       "implementation's spec binding")
    ok_cfg, diffs = agg.verify_config(impl.canonical_config(),
                                      impl.canonical_config())
    if not ok_cfg:  # defensive: canonical config must self-verify
        reasons.append(f"canonical config self-check failed: {diffs[:3]}")
    # §G.5 preconditions 2-3: owner approvals are recorded in the config
    od = impl.canonical_config()["owner_decisions"]
    for k in ("O-8", "O-4", "O-5", "O-7", "O-10", "O-12"):
        if k not in od:
            reasons.append(f"owner decision {k} not recorded")
    return (not reasons), reasons, rep


def gate1_assessment(evaluations):
    """§G.5 Gate 1: mu3 = mean acc65 over evaluations 6-8 of 8; five mutually
    exclusive, exhaustive bands; boundary values to the more conservative
    band; the trend modifier is reported in every band but never changes the
    band or the action."""
    accs = [e["acc65"] for e in evaluations]
    mu3 = sum(accs[5:8]) / 3.0
    p_u65 = 1.0 / 65.0
    three_p = 3.0 * p_u65
    if mu3 >= 0.5:
        band, reading, action = "G1-A", "Clear delayed-recall signal", \
            "Proceed to GRU-EGC derivation and implementation per plan; report curves."
    elif 0.125 < mu3 < 0.5:
        band, reading, action = "G1-B", \
            "Above the best trivial policy — genuine learning evidence, below the clear marker", \
            "Proceed to GRU-EGC derivation and implementation per plan; report curves and trend."
    elif three_p <= mu3 <= 0.125:
        band, reading, action = "G1-C", \
            "Above 3x uniform chance but at or below the trivial constant-symbol " \
            "predictor — NOT evidence of delayed recall", \
            "Run the §G.6 escalation grid; EGC spec-level work may continue; EGC " \
            "implementation gated on the grid outcome and an explicit reviewer decision."
    elif 0.02 < mu3 < three_p:
        band, reading, action = "G1-D", "Below 3x uniform chance", \
            "Run the §G.6 escalation grid; EGC spec-level work may continue; EGC " \
            "implementation gated on the grid outcome and an explicit reviewer decision."
    else:
        band, reading, action = "G1-E", "Indistinguishable from uniform chance", \
            "Record the negative result (preserved verbatim): 'GRU+BPTT did not learn " \
            "delayed copying beyond the constant-predictor regime at 120k tokens, seed 1, " \
            "T_w = 256.' Run the §G.6 grid once. If still at chance, EGC derivation " \
            "proceeds only after an explicit reviewer decision."
    trend = bool(accs[5] < accs[6] < accs[7])
    return {
        "mu3": mu3,
        "band": band,
        "reading": reading,
        "action": action,
        "trend_rising_last_three": trend,
        "trend_note": "reported in every band but never changes the band or "
                      "the action (§G.5)",
        "references": {
            "uniform65_acc65": p_u65,
            "three_x_chance": three_p,
            "constant_predictor": 0.125,
            "clear_delayed_recall_marker": 0.5,
            "pvalid_uniform65": 8.0 / 65.0,
            "acc8_chance": 0.125,
        },
        "last_three_acc65": accs[5:8],
        "band_language_rule": "G1-C values (including exactly 0.125) must be "
                              "reported as 'above uniform chance, at or below "
                              "the constant-symbol predictor; not evidence of "
                              "recall'; values in (0.125, 0.5) as 'above the "
                              "constant-symbol predictor, below the "
                              "clear-recall marker'",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 2.6 §G.4 Copy-64 pilot driver")
    ap.add_argument("--gate-report", default="outputs/gate0_report.json")
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--run-id", default="stage26_pilot_seed1")
    args = ap.parse_args(argv)

    ok, reasons, gate_rep = check_preconditions(args.gate_report)
    print("== §G.5 preconditions + BPTT Gate 0 ==")
    for r in reasons:
        print("  REFUSED:", r)
    if not ok:
        print("PILOT REFUSED — fix the preconditions and re-run.")
        return 2
    print(f"  gate report: PASS ({gate_rep['counts']})")
    print(f"  source binding: egc_nn260.py {gate_rep['source_sha256'][:16]}… (exact match)")
    print(f"  owner approvals recorded: O-8, O-4, O-5, O-7, O-10, O-12")
    print(f"  environment: {impl.environment_record()['platform']} "
          f"(sandbox — NOT the target laptop; no laptop claim is made)")

    cfg = impl.canonical_config()
    dims = {"H": 128, "vocab": 65}
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- D13 initialization (locked draw order), seed 1 ----
    P = impl.init_params(cfg["pilot"]["seed"], H=128, I1=65, vocab=65)
    M = {k: np.zeros_like(v) for k, v in P.items()}
    V = {k: np.zeros_like(v) for k, v in P.items()}
    init_hash = impl.params_hash(P)
    assert impl.param_count() == 231_363
    print(f"== initialization == seed={cfg['pilot']['seed']} params=231,363 "
          f"init_sha256={init_hash[:16]}…")

    # ---- streams (D15/D16, O-5/O-7) ----
    train_stream = impl.build_train_stream()
    val_stream = impl.build_val_stream()
    assert len(train_stream) == 120_004 and len(val_stream) == 5_164
    print("== streams == train: 120,004 tokens from PCG64(1001); "
          "validation: 40 episodes + 4 lookahead tokens from PCG64(12345)")

    # ---- bookkeeping ----
    registry = impl.MemoryRegistry(tw=256)
    tracker = impl.MemoryTracker()
    tracker.alloc("parameters", registry.total({"model"}))
    tracker.alloc("adam_m", registry.total({"optimizer"}))
    tracker.alloc("adam_v", registry.total({"optimizer"}))
    tracker.alloc("train_stream", 120_004 * 8)
    tracker.alloc("val_stream", 5_164 * 8)
    ops_train = impl.Ops()
    ops_eval = impl.Ops()
    window_records = []
    evaluations = []
    growth_table = []
    carry1 = np.zeros(128)
    carry2 = np.zeros(128)
    stats = {"tokens_streamed": 0, "windows_done": 0, "evals_done": 0,
             "discarded_loss_windows": 0, "discarded_grad_windows": 0}
    train_rng = np.random.Generator(np.random.PCG64(1001))
    _ = train_rng.integers(0, 8, size=8)     # advanced past the stream draw
    eval_windows = []
    for k in range(1, 9):
        # after the first window whose end >= 15,000*k (§G.4 cadence)
        eval_windows.append(math.ceil(15_000 * k / 256))
    eval_windows = sorted(set(min(w, 469) for w in eval_windows))
    assert len(eval_windows) == 8, eval_windows
    print(f"== cadence == evaluations after windows {eval_windows} "
          f"(ends {[w * 256 if w < 469 else 120_000 for w in eval_windows]})")

    t_start = time.time()
    t_train = 0.0
    t_eval = 0.0
    ext_cells_total = 0
    applied_steps = 0
    carry_hist = []

    for w in range(469):
        start = w * 256
        wlen = min(256, 120_000 - start)
        t0 = time.time()
        fwd = impl.run_window_forward(ops_train, P, train_stream, start, wlen,
                                      carry1, carry2, H=128, vocab=65)
        ext_cells_total += fwd["ext_cells"]
        loss_sum = float(sum(fwd["losses"]))
        skip = None
        grads = None
        if not math.isfinite(loss_sum):
            skip = "nonfinite_loss"
        else:
            grads = impl.window_backward(ops_train, P, fwd, H=128, vocab=65)
            if not all(np.all(np.isfinite(g)) for g in grads.values()):
                skip = "nonfinite_gradient"
        if skip is None:
            norms = impl.grad_norms(ops_train, grads)
            applied_steps += 1
            # D18: the per-tensor update count = number of applied steps
            impl.adam_step(ops_train, P, grads, M, V, applied_steps)
        else:
            norms = None
            stats[f"discarded_{skip.split('_')[1]}_windows"] = \
                stats.get(f"discarded_{skip.split('_')[1]}_windows", 0) + 1
        t_train += time.time() - t0
        # carry-out: the forward's own end states (produced before the update)
        carry1, carry2 = fwd["h1_end"], fwd["h2_end"]
        stats["tokens_streamed"] += wlen
        stats["windows_done"] = w + 1
        window_records.append({
            "window": w + 1, "start": start, "length": wlen,
            "losses": [float(x) for x in fwd["losses"]],
            "loss_sum": loss_sum,
            "grad_norms": None if norms is None else
                          [float(norms[k]) for k in impl.PARAM_ORDER],
            "adam_applied": skip is None, "skip_reason": skip,
        })
        if (w + 1) in eval_windows:
            t1 = time.time()
            # F6-ISO-1a in anger: fingerprint before/after the evaluation
            fp_before = impl.state_fingerprint(P, M, V, carry1, carry2,
                                               stats, train_rng.bit_generator.state)
            m = impl.evaluate(ops_eval, P, val_stream, H=128, vocab=65,
                              n_processed=5_160)
            fp_after = impl.state_fingerprint(P, M, V, carry1, carry2,
                                              stats, train_rng.bit_generator.state)
            assert fp_before == fp_after, \
                f"evaluation mutated the training state at eval {len(evaluations) + 1}"
            stats["evals_done"] += 1
            rss = impl.current_rss_kb()
            tracker.alloc("window_step_cache", 256 * registry.step_cache_bytes)
            peak_cache = tracker.peak["window_step_cache"]
            tracker.free("window_step_cache")
            growth_table.append({
                "eval_index": stats["evals_done"],
                "tokens_streamed": stats["tokens_streamed"],
                "model_bytes": registry.total(),
                "live_bytes": tracker.live_total(),
                "peak_window_cache_bytes": peak_cache,
                "rss_current_kb": rss["rss_current_kb"],
                "rss_peak_kb": rss["rss_peak_kb"],
            })
            evaluations.append({
                "eval_index": stats["evals_done"],
                "tokens_streamed": stats["tokens_streamed"],
                "acc65": m["acc65"], "acc8": m["acc8"], "pvalid": m["pvalid"],
                "scored_positions": m["scored_positions"],
                "val_ce_sum": m["val_ce_sum"],
                "val_aux_sums": [float(x) for x in m["val_aux_sums"]],
                "ext_cells_eval": m["ext_cells"],
                "fingerprint_unchanged": True,
                "wall_clock_s": round(time.time() - t1, 3),
            })
            t_eval += time.time() - t1
            e = evaluations[-1]
            print(f"  eval {e['eval_index']}/8 @ {e['tokens_streamed']:>6d} tokens: "
                  f"acc65={e['acc65']:.4f} acc8={e['acc8']:.4f} "
                  f"pvalid={e['pvalid']:.4f} (fingerprint unchanged)")

    t_total = time.time() - t_start
    assert stats["tokens_streamed"] == 120_000, stats["tokens_streamed"]
    assert stats["windows_done"] == 469
    assert len(evaluations) == 8

    g1 = gate1_assessment(evaluations)
    print("== Gate 1 ==")
    print(f"  mu3 (evals 6-8 mean acc65) = {g1['mu3']:.6f}")
    print(f"  band: {g1['band']} — {g1['reading']}")
    print(f"  trend rising (last three): {g1['trend_rising_last_three']}")
    print(f"  action: {g1['action']}")
    print(f"  NOTE: values at or below 0.125 are NOT delayed recall (constant-"
          f"predictor reference); see §G.2/§G.5.")

    rss_final = impl.current_rss_kb()
    tokens_per_sec = 120_000 / t_train if t_train > 0 else None
    run = {
        "run_id": args.run_id,
        "kind": "stage26_pilot",
        "source_sha256": sha256_file(os.path.join(HERE, "egc_nn260.py")),
        "source_files": {
            "egc_nn260.py": sha256_file(os.path.join(HERE, "egc_nn260.py")),
            "fd_reference260.py": sha256_file(os.path.join(HERE, "fd_reference260.py")),
            "test_stage260.py": sha256_file(os.path.join(HERE, "test_stage260.py")),
            "run_stage260.py": sha256_file(os.path.join(HERE, "run_stage260.py")),
            "aggregate_stage260.py": sha256_file(os.path.join(HERE, "aggregate_stage260.py")),
        },
        "gate_report": {
            "path": os.path.abspath(args.gate_report),
            "gate": gate_rep["gate"],
            "counts": gate_rep["counts"],
            "source_sha256": gate_rep.get("source_sha256"),
        },
        "spec_version": impl.SPEC_VERSION,
        "spec_sha256": impl.SPEC_SHA256,
        "config": cfg,
        "environment": impl.environment_record(),
        "initialization": {"seed": cfg["pilot"]["seed"],
                           "params_sha256": init_hash,
                           "parameter_count": 231_363},
        "results": {
            "windows": stats["windows_done"],
            "tokens_trained": stats["tokens_streamed"],
            "ext_cells": ext_cells_total,
            "discarded_loss_windows": stats["discarded_loss_windows"],
            "discarded_grad_windows": stats["discarded_grad_windows"],
            "eval_positions_processed": 8 * 5_160,
            "eval_calls": 8,
            "evaluations": evaluations,
            "gate1": g1,
            "final": {
                "train_wall_clock_s": round(t_train, 2),
                "eval_wall_clock_s": round(t_eval, 2),
                "total_wall_clock_s": round(t_total, 2),
                "train_tokens_per_sec": tokens_per_sec,
                "eval_tokens_per_sec": (8 * 5_160 / t_eval) if t_eval > 0 else None,
                "final_acc65": evaluations[-1]["acc65"],
                "final_acc8": evaluations[-1]["acc8"],
                "final_pvalid": evaluations[-1]["pvalid"],
                "fingerprint_checks_passed": 8,
            },
        },
        "op_counters": {"train": dict(ops_train.t), "eval": dict(ops_eval.t)},
        "memory": {
            "registry": registry.as_dict(),
            "tracker": tracker.as_dict(),
            "growth_table": growth_table,
            "rss_final": rss_final,
        },
        "window_records": window_records,
    }
    out_path = os.path.join(args.out_dir, f"{args.run_id}.json")
    with open(out_path, "w") as f:
        json.dump(_jsonable(run), f, indent=1)
    print(f"== run JSON written: {out_path} ==")

    # FLOPs self-check (the aggregator re-verifies this independently)
    ok_f, why_f = agg.flops_check(run)
    print(f"== FLOPs consistency: {'OK' if ok_f else 'FAILED'} ({why_f}) ==")
    if not ok_f:
        return 3

    # human-readable summary
    lines = []
    lines.append("Stage 2.6 §G.4 Copy-64 pilot — GRU + BPTT only (spec v1.3.5)")
    lines.append(f"run_id: {args.run_id}; seed 1; 120,000 trained tokens; T_w=256")
    lines.append(f"BPTT Gate 0: PASS ({gate_rep['counts']}) — source-bound to "
                 f"egc_nn260.py {gate_rep['source_sha256'][:16]}…")
    lines.append("")
    lines.append("evaluations (acc65 / acc8 / pvalid):")
    for e in evaluations:
        lines.append(f"  {e['eval_index']}: @{e['tokens_streamed']:>6d} tokens  "
                     f"{e['acc65']:.4f} / {e['acc8']:.4f} / {e['pvalid']:.4f}")
    lines.append("")
    lines.append(f"Gate 1: mu3 = {g1['mu3']:.6f} -> band {g1['band']}")
    lines.append(f"  reading: {g1['reading']}")
    lines.append(f"  trend rising (last three): {g1['trend_rising_last_three']} (reported only)")
    lines.append(f"  action: {g1['action']}")
    lines.append("")
    lines.append("References: uniform-65 acc65 = 0.015385; 3x chance = 0.046154; "
                 "constant-symbol predictor = 0.125; clear marker = 0.5.")
    lines.append("Any value at or below 0.125 is NOT delayed recall (the constant-"
                 "symbol policy scores 0.125 on uniform content).")
    lines.append("")
    lines.append(f"compute environment: {run['environment']['platform']} — a sandbox, "
                 f"NOT the target laptop; no laptop-performance or offline-feasibility "
                 f"claim is made (§E.5, §G.7).")
    lines.append(f"training wall-clock: {t_train:.1f} s ({tokens_per_sec:,.0f} tokens/s "
                 f"train-only); eval wall-clock: {t_eval:.1f} s.")
    lines.append(f"discarded windows (D14): loss={stats['discarded_loss_windows']} "
                 f"grad={stats['discarded_grad_windows']}.")
    summary_path = os.path.join(args.out_dir, f"{args.run_id}_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"== summary written: {summary_path} ==")
    return 0


if __name__ == "__main__":
    sys.exit(main())
