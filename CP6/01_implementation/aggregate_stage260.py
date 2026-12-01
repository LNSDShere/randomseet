"""Stage 2.6 — aggregator and run verification (§F.0.2, §F.9, §G.5).

Provides the exact-hash / config-identity / run-set / FLOPs-consistency
enforcement that the §F.9 Gate 0 tests exercise and that the pilot's
delivery pipeline uses.  Repairs the master §20 defect classes:
nonempty-hash checks, incomplete run sets, and flag-but-include FLOPs rows.
"""

import hashlib
import json
import os

import egc_nn260 as impl

# §E.3 (v1.3.5) closed-form per-token / per-cell MAC-equivalents at the pilot
# configuration (H=128, I1=65, vocab=65).
PILOT_MAC_PER_TOKEN = 665_472          # mm_mac 435,328 + rank1_mul 230,144
PILOT_EXT_MAC_PER_CELL = 74_112        # layer-1-only forward cell
PILOT_EVAL_MAC_PER_POSITION = 230_144  # forward mm only (cells + heads)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deep_diff(a, b, path="$"):
    """Every nested field compared (F9-CFG-1).  Returns a list of mismatch
    descriptions with their full paths."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}.{k}"
            if k not in a:
                out.append(f"{p}: missing in expected")
            elif k not in b:
                out.append(f"{p}: missing in actual")
            else:
                out.extend(deep_diff(a[k], b[k], p))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: list length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out.extend(deep_diff(x, y, f"{path}[{i}]"))
    else:
        if type(a) is not type(b) or a != b:
            out.append(f"{path}: {a!r} != {b!r}")
    return out


def verify_config(expected, actual):
    """F9-CFG-1: configuration identity — every nested field compared; any
    mismatch means the run is refused."""
    diffs = deep_diff(expected, actual)
    return (len(diffs) == 0), diffs


def verify_source_hash(recorded, expected):
    """F9-AGG-1 / §F.0.2: the EXACT required hash (not merely nonemptiness)."""
    if recorded is None:
        return False, "source_sha256 missing from the run record"
    if not isinstance(recorded, str):
        return False, "source_sha256 is not a string"
    if recorded == expected:
        return True, None
    return False, f"source_sha256 {recorded[:16]}… != required exact hash {expected[:16]}…"


def check_run_set(found, expected):
    """F9-AGG-2: run-set completeness — exactly the expected standard runs
    (at BPTT Gate 0 pilot scope: the single §G.4 pilot run)."""
    found_list = list(found)
    expected_list = list(expected)
    dupes = sorted({r for r in found_list if found_list.count(r) > 1})
    missing = sorted(set(expected_list) - set(found_list))
    extra = sorted(set(found_list) - set(expected_list))
    reasons = []
    if dupes:
        reasons.append(f"duplicate runs: {dupes}")
    if missing:
        reasons.append(f"missing runs: {missing}")
    if extra:
        reasons.append(f"unexpected extra runs: {extra}")
    if len(found_list) != len(set(found_list)):
        reasons.append("run-set cardinality mismatch (duplicates present)")
    return (not reasons), "; ".join(reasons)


def expected_train_mac(trained_tokens, ext_cells):
    return trained_tokens * PILOT_MAC_PER_TOKEN + ext_cells * PILOT_EXT_MAC_PER_CELL


def expected_eval_mac(eval_positions, eval_calls):
    return eval_positions * PILOT_EVAL_MAC_PER_POSITION + eval_calls * 4 * PILOT_EXT_MAC_PER_CELL


def flops_check(run):
    """F9-AGG-3: rows failing the FLOPs-consistency check are EXCLUDED from
    comparison tables and listed separately (integer-exact, tolerance zero).

    Recomputes the expected per-tag MAC-equivalent totals (mm_mac + rank1_mul)
    from the run's own declared counters and compares with the recorded
    §E.3 op-counter totals."""
    ops = run["op_counters"]
    train_mac = ops["train"]["mm_mac"] + ops["train"]["rank1_mul"]
    eval_mac = ops["eval"]["mm_mac"] + ops["eval"]["rank1_mul"]
    exp_train = expected_train_mac(run["results"]["tokens_trained"],
                                   run["results"]["ext_cells"])
    exp_eval = expected_eval_mac(run["results"]["eval_positions_processed"],
                                 run["results"]["eval_calls"])
    reasons = []
    if train_mac != exp_train:
        reasons.append(f"train MAC-equiv {train_mac} != expected {exp_train}")
    if eval_mac != exp_eval:
        reasons.append(f"eval MAC-equiv {eval_mac} != expected {exp_eval}")
    if ops["train"]["vec_dot"] != 0:
        reasons.append(f"train vec_dot {ops['train']['vec_dot']} != 0 (OC-11)")
    return (not reasons), "; ".join(reasons) if reasons else "consistent"


def load_run(path):
    with open(path) as f:
        return json.load(f)


def aggregate(run_paths, expected_source_hash, expected_run_ids, spec_sha=None):
    """Aggregate and verify a run set.  Returns a report dict with the
    comparison table (verified rows only) and the separately-listed rows that
    failed verification (F9-AGG-3 repairs master §20's flag-but-include)."""
    report = {
        "expected_source_sha256": expected_source_hash,
        "expected_run_ids": list(expected_run_ids),
        "rows": [],
        "excluded_rows": [],
        "run_set_check": None,
        "spec_sha256_expected": spec_sha,
    }
    found_ids = []
    for path in run_paths:
        try:
            run = path if isinstance(path, dict) else load_run(path)
        except Exception as e:                                   # noqa: BLE001
            report["excluded_rows"].append({"path": str(path), "reason": f"unreadable: {e}"})
            continue
        rid = run.get("run_id", str(path))
        found_ids.append(rid)
        ok_h, why_h = verify_source_hash(run.get("source_sha256"),
                                         expected_source_hash)
        ok_c, diffs = verify_config(impl.canonical_config(), run.get("config", {}))
        ok_f, why_f = flops_check(run)
        row = {
            "run_id": rid,
            "source_hash_ok": ok_h,
            "config_ok": ok_c,
            "flops_ok": ok_f,
        }
        reasons = []
        if not ok_h:
            reasons.append(why_h)
        if not ok_c:
            reasons.append("config mismatch: " + "; ".join(diffs[:5]))
        if not ok_f:
            reasons.append(why_f)
        if spec_sha is not None and run.get("spec_sha256") != spec_sha:
            reasons.append(f"spec_sha256 {run.get('spec_sha256')} != {spec_sha}")
        if reasons:
            row["reason"] = "; ".join(reasons)
            report["excluded_rows"].append(row)
        else:
            res = run["results"]
            row.update({
                "tokens_trained": res["tokens_trained"],
                "seed": run.get("config", {}).get("pilot", {}).get("seed"),
                "evals": len(res.get("evaluations", [])),
                "mu3": res.get("gate1", {}).get("mu3"),
                "band": res.get("gate1", {}).get("band"),
                "final_acc65": res.get("evaluations", [{}])[-1].get("acc65") if res.get("evaluations") else None,
                "tokens_per_sec": res.get("final", {}).get("train_tokens_per_sec"),
                "discarded_windows": (res.get("discarded_loss_windows", 0)
                                      + res.get("discarded_grad_windows", 0)),
            })
            report["rows"].append(row)
    ok_set, why_set = check_run_set(found_ids, expected_run_ids)
    report["run_set_check"] = {"ok": ok_set, "reason": why_set}
    report["complete"] = (ok_set and not report["excluded_rows"] and len(report["rows"]) == len(expected_run_ids))
    return report
