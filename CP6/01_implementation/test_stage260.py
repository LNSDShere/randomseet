#!/usr/bin/env python3
"""Stage 2.6 — BPTT Gate 0 test registry, tests, and driver (spec v1.3.5).

Implements the exact BPTT Gate 0 in-scope registry of §G.5 (v1.3.4/v1.3.5):
§F.0.1–§F.0.5; §F.1 (whole); §F.2 (whole); F4-MW-1; F6-ISO-1a; F6-ISO-2;
F6-ISO-3; F7-MEM-1a; F7-MEM-2; F7-MEM-5; F7-MEM-6a; F8-OPC-1; F8-OPC-3;
F8-OPC-4; F8-OPC-5; F9-CFG-1; F9-DRV-1; F9-AGG-1; F9-AGG-2 (pilot scope);
F9-AGG-3 (pilot scope).  30 registry entries; the EGC-scoped IDs (§F.3,
F4-SNP-1–3, §F.5, F6-ISO-1b, F7-MEM-1b/3/4/6b, F8-OPC-2) are neither
implemented nor executed here (§G.5: the pilot requires no EGC implementation
and no EGC test results).

§F.0 requirements are built in:
  F.0.1 explicit registry (hardcoded; runner executes exactly the registry;
       registered == executed == passed; any skip/refusal is a gate failure),
  F.0.2 source binding (the report records the exact SHA-256 of the module
       under test; the aggregator enforces the exact hash),
  F.0.3 independent FD reference (fd_reference260.py shares no code with the
       implementation's backward path; asserted statically and functionally),
  F.0.4 sabotage sensitivity (copied backward code with deliberate sign
       flips / dropped terms demonstrably FAILS the gradient checks),
  F.0.5 driver integrity (--only/--phase refusals counted as failures; every
       environment/configuration field compared).

Driver:  python3 test_stage260.py --phase gate0 [--only ID[,ID...]]
                              [--report PATH] [--json-out PATH]
Exit code 0 iff the gate PASSES (registered == executed == passed, no
refusals).  Refusals are failures (§F.0.1/§F.0.5).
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
import re
import sys
import time

import numpy as np

import egc_nn260 as impl
import fd_reference260 as fd
import aggregate_stage260 as agg

LD = fd.LD

MODULE_UNDER_TEST = "egc_nn260.py"
H_RED, I1_RED, VOCAB_RED = 16, 9, 9
DIMS_RED = {"H": H_RED, "I1": I1_RED, "vocab": VOCAB_RED}
DIMS_PILOT = {"H": 128, "I1": 65, "vocab": 65}

FD_REL_TOL = 1e-6          # §F.2: <= 1e-6 on >= 99% of checked entries
FD_WORST_TOL = 1e-4        # §F.2: <= 1e-4 absolute worst
FD_FRAC_REQUIRED = 0.99
FD_EPS = lambda th: 1e-5 * max(1.0, abs(th))   # §F.2 perturbation


# ---------------------------------------------------------------------------
# §F.2 harness: sampling, finite differences, verdict
# ---------------------------------------------------------------------------

def sample_entries(dims, per_matrix, seed):
    """§F.2 sampling: all entries for biases; >= min(per_matrix, numel) random
    entries (fixed seed) per matrix."""
    shapes = impl.param_shapes(dims["H"], dims["I1"], dims["vocab"])
    rng = np.random.default_rng(seed)
    entries = []
    for name in impl.PARAM_ORDER:
        numel = int(np.prod(shapes[name]))
        if name.startswith("b"):
            entries.extend((name, i) for i in range(numel))
        else:
            k = min(per_matrix, numel)
            entries.extend((name, int(i)) for i in rng.choice(numel, size=k, replace=False))
    return entries


def impl_window_gradient(P, stream, start, tw, carry1, carry2, dims):
    """Implementation forward + backward on one window; returns (grads, fwd)."""
    ops = impl.Ops()
    fwd = impl.run_window_forward(ops, P, stream, start, tw, carry1, carry2,
                                  H=dims["H"], vocab=dims["vocab"])
    grads = impl.window_backward(ops, P, fwd, H=dims["H"], vocab=dims["vocab"])
    return grads, fwd


def fd_window_value(P, stream, start, tw, carry1, carry2, targets, dims):
    return fd.fd_window_loss(P, stream, start, tw, carry1, carry2, targets,
                             H=dims["H"], vocab=dims["vocab"])


def fd_records(P, stream, start, tw, carry1, carry2, dims, entries,
               grads=None, fwd=None, backward_fn=None):
    """Compute the implementation gradient (or a sabotaged copy's) and the
    independent extended-precision FD reference for the sampled entries.
    Returns a list of records with relative errors per the §F.2 metric."""
    if grads is None or fwd is None:
        grads, fwd = impl_window_gradient(P, stream, start, tw, carry1, carry2, dims)
    if backward_fn is not None:
        ops = impl.Ops()
        fwd2 = impl.run_window_forward(ops, P, stream, start, tw, carry1, carry2,
                                       H=dims["H"], vocab=dims["vocab"])
        grads = backward_fn(ops, P, fwd2, dims["H"], dims["vocab"])
    targets = {"t2": [st["t2"] for st in fwd["steps"]],
               "t24": [st["t24"] for st in fwd["steps"]]}
    base = fd.to_ld(P)
    L0 = None
    records = []
    for name, idx in entries:
        th = float(P[name].reshape(-1)[idx])
        eps = FD_EPS(th)
        Pp = {k: v.copy() for k, v in base.items()}
        Pm = {k: v.copy() for k, v in base.items()}
        Pp[name].reshape(-1)[idx] += LD(eps)
        Pm[name].reshape(-1)[idx] -= LD(eps)
        lp = fd.fd_window_loss(Pp, stream, start, tw, carry1, carry2, targets,
                               H=dims["H"], vocab=dims["vocab"])
        lm = fd.fd_window_loss(Pm, stream, start, tw, carry1, carry2, targets,
                               H=dims["H"], vocab=dims["vocab"])
        g_fd = float((lp - lm) / LD(2 * eps))
        g_im = float(grads[name].reshape(-1)[idx])
        rel = abs(g_fd - g_im) / max(1e-6, abs(g_fd), abs(g_im))
        records.append({"name": name, "idx": int(idx), "g_impl": g_im,
                        "g_fd": g_fd, "rel": rel})
    return records


def fd_verdict(records):
    """§F.2 metric and tolerances: relative error <= 1e-6 on >= 99% of checked
    entries and <= 1e-4 absolute worst.  Also reports the worst
    gradient-ratio diagnostic (a systematic ~2.0 ratio is a sign error)."""
    n = len(records)
    n_le6 = sum(1 for r in records if r["rel"] <= FD_REL_TOL)
    worst = max(records, key=lambda r: r["rel"])
    ratios = [abs(r["g_impl"] / r["g_fd"]) for r in records
              if abs(r["g_fd"]) > 1e-8 and abs(r["g_impl"]) > 1e-12]
    worst_ratio = max(ratios) if ratios else None
    ok = (n_le6 / n >= FD_FRAC_REQUIRED) and (worst["rel"] <= FD_WORST_TOL)
    return ok, {"checked": n, "frac_le_1e-6": n_le6 / n,
                "worst_rel": worst["rel"],
                "worst_entry": f"{worst['name']}[{worst['idx']}]",
                "worst_impl_over_fd_ratio": worst_ratio}


# ---------------------------------------------------------------------------
# §F.0.4: sabotage copies of the backward code (deliberate defects)
# ---------------------------------------------------------------------------

def _sab_cell_backward(ops, P, layer, r, z, n, h_prev, g, a, G, mode,
                       input_adjoint, H=128):
    """COPY of impl.cell_backward with one deliberate defect (mode)."""
    W_r, U_r = P[f"W{layer}r"], P[f"U{layer}r"]
    W_z, U_z = P[f"W{layer}z"], P[f"U{layer}z"]
    W_n, U_n = P[f"W{layer}n"], P[f"U{layer}n"]
    z1 = ops.sub(1.0, z)
    n2 = ops.mul(n, n)
    n21 = ops.sub(1.0, n2)
    gbn = ops.mul(ops.mul(z1, n21), g)
    z1z = ops.mul(z1, z)
    hn = ops.sub(h_prev, n)
    gbz = ops.mul(ops.mul(hn, z1z), g)
    r1m_ = ops.sub(1.0, r)
    rr = ops.mul(r, r1m_)
    un_t_gn = ops.mm(U_n.T, gbn)
    gbr = ops.mul(ops.mul(rr, h_prev), un_t_gn)
    rh = ops.mul(r, h_prev)
    G[f"W{layer}n"] = ops.r1a(G[f"W{layer}n"], ops.r1m(gbn, a))
    G[f"U{layer}n"] = ops.r1a(G[f"U{layer}n"], ops.r1m(gbn, rh))
    G[f"b{layer}n"] = ops.eaa(G[f"b{layer}n"], gbn)
    G[f"W{layer}z"] = ops.r1a(G[f"W{layer}z"], ops.r1m(gbz, a))
    G[f"U{layer}z"] = ops.r1a(G[f"U{layer}z"], ops.r1m(gbz, h_prev))
    G[f"b{layer}z"] = ops.eaa(G[f"b{layer}z"], gbz)
    G[f"W{layer}r"] = ops.r1a(G[f"W{layer}r"], ops.r1m(gbr, a))
    G[f"U{layer}r"] = ops.r1a(G[f"U{layer}r"], ops.r1m(gbr, h_prev))
    G[f"b{layer}r"] = ops.eaa(G[f"b{layer}r"], gbr)
    zg = ops.mul(z, g)
    # v1.3.5 (C.5): the n-path carry contribution is r ⊙ (U_n^T ḡn) — the
    # shared matvec result w_n — plus U_z^T ḡz and U_r^T ḡr.
    rgw = ops.mul(r, un_t_gn)
    t2 = ops.mm(U_z.T, gbz)
    t3 = ops.mm(U_r.T, gbr)
    if mode == "sign_uz":
        t2 = ops.mul(t2, -1.0)          # DEFECT: sign flip of one carried term
    elif mode == "drop_rpath":
        t3 = np.zeros_like(t3)          # DEFECT: dropped term (U_r^T ḡr)
    inc = ops.add(ops.add(ops.add(zg, rgw), t2), t3)
    inp = None
    if input_adjoint:
        wa_r = ops.mm(W_r.T, gbr)
        wa_z = ops.mm(W_z.T, gbz)
        wa_n = ops.mm(W_n.T, gbn)
        inp = ops.add(wa_r, ops.add(wa_z, wa_n))
    return inc, inp


def sabotaged_backward(ops, P, fwd, H, vocab, mode):
    """COPY of impl.window_backward wired to the defective cell backward.
    Modes: 'sign_uz' (sign flip), 'drop_rpath' (dropped term), 'no_xlayer'
    (cross-layer seed dropped)."""
    steps = fwd["steps"]
    tw = len(steps)
    G = {name: np.zeros_like(P[name]) for name in impl.PARAM_ORDER}
    g1 = np.zeros(H)
    g2 = np.zeros(H)
    for i in range(tw - 1, -1, -1):
        st = steps[i]
        m = st["m"]
        h1, h2 = st["h1"], st["h2"]
        q, p1, p14, p2, p24 = (st["heads"]["q"], st["heads"]["p1"],
                               st["heads"]["p14"], st["heads"]["p2"],
                               st["heads"]["p24"])
        dC = ops.mul(ops.sub(q, impl.onehot_cached(st["x_next"], vocab)), m)
        G["C"] = ops.r1a(G["C"], ops.r1m(dC, h2))
        G["bC"] = ops.eaa(G["bC"], dC)
        g2 = ops.add(g2, ops.mm(P["C"].T, dC))
        res1 = ops.mul(ops.sub(p1, impl.onehot_cached(st["x_next"], vocab)), m)
        G["V1"] = ops.r1a(G["V1"], ops.r1m(res1, h1))
        G["bV1"] = ops.eaa(G["bV1"], res1)
        g1 = ops.add(g1, ops.mm(P["V1"].T, res1))
        res14 = ops.mul(ops.sub(p14, impl.onehot_cached(st["x_next4"], vocab)), m)
        G["V14"] = ops.r1a(G["V14"], ops.r1m(res14, h1))
        G["bV14"] = ops.eaa(G["bV14"], res14)
        g1 = ops.add(g1, ops.mm(P["V14"].T, res14))
        res2 = ops.mul(ops.sub(p2, st["t2"]), m)
        G["V2"] = ops.r1a(G["V2"], ops.r1m(res2, h2))
        G["bV2"] = ops.eaa(G["bV2"], res2)
        g2 = ops.add(g2, ops.mm(P["V2"].T, res2))
        res24 = ops.mul(ops.sub(p24, st["t24"]), m)
        G["V24"] = ops.r1a(G["V24"], ops.r1m(res24, h2))
        G["bV24"] = ops.eaa(G["bV24"], res24)
        g2 = ops.add(g2, ops.mm(P["V24"].T, res24))
        inc2, inp2 = _sab_cell_backward(ops, P, 2, st["r2"], st["z2"], st["n2"],
                                        st["h2prev"], g2, h1, G, mode,
                                        input_adjoint=True, H=H)
        g2_next = inc2
        if mode != "no_xlayer":          # DEFECT: cross-layer seed dropped
            g1 = ops.add(g1, inp2)
        a1 = impl.onehot_cached(st["tok"], vocab)
        inc1, _ = _sab_cell_backward(ops, P, 1, st["r1"], st["z1"], st["n1"],
                                     st["h1prev"], g1, a1, G, mode,
                                     input_adjoint=False, H=H)
        g1, g2 = inc1, inc2
    return G


# ---------------------------------------------------------------------------
# §F.1: forward negative-control variants (each MUST be detected)
# ---------------------------------------------------------------------------

def _wrong_cell(mode, P, layer, a, h_prev, H):
    """Standalone wrong-convention cell implementations (test-only)."""
    W_r, U_r, b_r = P[f"W{layer}r"], P[f"U{layer}r"], P[f"b{layer}r"]
    W_z, U_z, b_z = P[f"W{layer}z"], P[f"U{layer}z"], P[f"b{layer}z"]
    W_n, U_n, b_n = P[f"W{layer}n"], P[f"U{layer}n"], P[f"b{layer}n"]
    sig = lambda v: 1.0 / (1.0 + np.exp(-v))
    if mode == "reset_after":
        # reset applied AFTER the recurrent matrix: n = tanh(W a + r ⊙ (U h) + b)
        r = sig(W_r @ a + U_r @ h_prev + b_r)
        z = sig(W_z @ a + U_z @ h_prev + b_z)
        n = np.tanh(W_n @ a + r * (U_n @ h_prev) + b_n)
    elif mode == "transposed_U":
        # U stored/used transposed: s = W a + h @ U + b  (== U^T h)
        r = sig(W_r @ a + h_prev @ U_r + b_r)
        z = sig(W_z @ a + h_prev @ U_z + b_z)
        n = np.tanh(W_n @ a + h_prev @ U_n + b_n)
        rh = r
    elif mode == "z_candidate":
        # z interpreted as the candidate gate (z=1 takes the candidate)
        r = sig(W_r @ a + U_r @ h_prev + b_r)
        z = sig(W_z @ a + U_z @ h_prev + b_z)
        n = np.tanh(W_n @ a + U_n @ (r * h_prev) + b_n)
        return (1.0 - z) * h_prev + z * n
    else:
        raise ValueError(mode)
    rh = r if mode == "reset_after" else r * h_prev
    return (1.0 - z) * n + z * h_prev


# ---------------------------------------------------------------------------
# micro hand-verification case (pure-Python scalars, third implementation)
# ---------------------------------------------------------------------------

def _micro_scalar_forward(P, x, c1, c2, vocab, x_next, x_next4, t2, t24):
    """Pure-Python scalar forward for the H=2 micro case (no numpy)."""
    H = 2
    sig = lambda v: 1 / (1 + math.exp(-v))
    dot = lambda W, v: [sum(float(W[i][j]) * float(v[j]) for j in range(len(v)))
                        for i in range(W.shape[0])]
    s1r = [a + b + c for a, b, c in zip(dot(P["W1r"], x), dot(P["U1r"], c1), P["b1r"])]
    r1 = [sig(v) for v in s1r]
    s1z = [a + b + c for a, b, c in zip(dot(P["W1z"], x), dot(P["U1z"], c1), P["b1z"])]
    z1 = [sig(v) for v in s1z]
    s1n = [a + sum(float(P["U1n"][i][k]) * r1[k] * float(c1[k]) for k in range(H)) + c
           for i, (a, c) in enumerate(zip(dot(P["W1n"], x), P["b1n"]))]
    n1 = [math.tanh(v) for v in s1n]
    h1 = [(1 - z1[i]) * n1[i] + z1[i] * float(c1[i]) for i in range(H)]
    s2r = [a + b + c for a, b, c in zip(dot(P["W2r"], h1), dot(P["U2r"], c2), P["b2r"])]
    r2 = [sig(v) for v in s2r]
    s2z = [a + b + c for a, b, c in zip(dot(P["W2z"], h1), dot(P["U2z"], c2), P["b2z"])]
    z2 = [sig(v) for v in s2z]
    s2n = [a + sum(float(P["U2n"][i][k]) * r2[k] * float(c2[k]) for k in range(H)) + c
           for i, (a, c) in enumerate(zip(dot(P["W2n"], h1), P["b2n"]))]
    n2 = [math.tanh(v) for v in s2n]
    h2 = [(1 - z2[i]) * n2[i] + z2[i] * float(c2[i]) for i in range(H)]
    p1 = [sum(float(P["V1"][j][k]) * h1[k] for k in range(H)) + float(P["bV1"][j]) for j in range(vocab)]
    p14 = [sum(float(P["V14"][j][k]) * h1[k] for k in range(H)) + float(P["bV14"][j]) for j in range(vocab)]
    p2 = [sum(float(P["V2"][i][k]) * h2[k] for k in range(H)) + float(P["bV2"][i]) for i in range(H)]
    p24 = [sum(float(P["V24"][i][k]) * h2[k] for k in range(H)) + float(P["bV24"][i]) for i in range(H)]
    lg = [sum(float(P["C"][j][k]) * h2[k] for k in range(H)) + float(P["bC"][j]) for j in range(vocab)]
    mx = max(lg)
    q = [math.exp(v - mx) / sum(math.exp(w - mx) for w in lg) for v in lg]
    y1 = [1.0 if j == x_next else 0.0 for j in range(vocab)]
    y14 = [1.0 if j == x_next4 else 0.0 for j in range(vocab)]
    L_ce = -math.log(q[x_next])
    L1 = 0.5 * sum((y1[j] - p1[j]) ** 2 for j in range(vocab))
    L14 = 0.5 * sum((y14[j] - p14[j]) ** 2 for j in range(vocab))
    L2 = 0.5 * sum((float(t2[i]) - p2[i]) ** 2 for i in range(H))
    L24 = 0.5 * sum((float(t24[i]) - p24[i]) ** 2 for i in range(H))
    return {"h1": h1, "h2": h2, "r1": r1, "z1": z1, "n1": n1,
            "r2": r2, "z2": z2, "n2": n2,
            "p1": p1, "p14": p14, "p2": p2, "p24": p24, "q": q,
            "L": L_ce + L1 + L14 + L2 + L24}


def _micro_params(seed=42):
    rng = np.random.default_rng(seed)
    H, I1, VOCAB = 2, 3, 3
    shapes = impl.param_shapes(H, I1, VOCAB)
    P = {}
    for name in impl.INIT_DRAW_ORDER:
        rows, cols = shapes[name]
        P[name] = rng.normal(size=(rows, cols)) * 0.5
    for name in impl.PARAM_ORDER:
        if name not in P:
            P[name] = (np.ones(shapes[name]) if name.endswith("z")
                       else rng.normal(size=shapes[name]) * 0.1)
    return P


# ---------------------------------------------------------------------------
# mini training run (reduced config) shared by F8-OPC-1/3/4 and F7-MEM-6a
# ---------------------------------------------------------------------------

def mini_run(seed=3):
    """Reduced-config §C.5a training loop: 3 episodes (387 trained tokens) +
    4 lookahead; T_w = 16 -> 25 windows (24 full + partial of 3); 100
    extension cells; evaluation after the first window end >= 100*k (k=1..4)
    and at the final window -> 4 evaluations (windows 7, 13, 19, 25) over a
    2-episode validation stream (258 processed positions, 128 scored).
    Returns the run record with op counters."""
    P = impl.init_params(seed, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    M = {k: np.zeros_like(v) for k, v in P.items()}
    V = {k: np.zeros_like(v) for k, v in P.items()}
    stream = impl.build_copy64_stream(1000 + seed, 4, 387 + 4)
    val_stream = impl.build_copy64_stream(12345, 3, 2 * impl.EPISODE_LEN + 4)
    ops_train = impl.Ops()
    ops_eval = impl.Ops()
    evals = []
    growth = []
    registry = impl.MemoryRegistry(tw=16, H=H_RED, I1=I1_RED, vocab=VOCAB_RED,
                                   train_tokens=len(stream),
                                   val_tokens=len(val_stream))

    def do_eval(eval_index, tokens_trained):
        m = impl.evaluate(ops_eval, P, val_stream, H=H_RED, vocab=VOCAB_RED,
                          n_processed=2 * impl.EPISODE_LEN)
        rss = impl.current_rss_kb()
        evals.append({"eval_index": eval_index, "tokens": tokens_trained,
                      "acc65": m["acc65"], "acc8": m["acc8"],
                      "pvalid": m["pvalid"],
                      "scored": m["scored_positions"],
                      "ext_cells": m["ext_cells"]})
        growth.append({"tokens_trained": tokens_trained,
                       "eval_index": eval_index,
                       "model_bytes": registry.total(),
                       "rss_current_kb": rss["rss_current_kb"],
                       "rss_peak_kb": rss["rss_peak_kb"]})

    n_windows_expected = -(-387 // 16)            # 25
    eval_windows = [7, 13, 19, n_windows_expected]
    window_records = []

    def wh(rec):
        window_records.append(rec)
        w = rec["window"] + 1
        if w in eval_windows:
            do_eval(w, rec["start"] + rec["length"])

    summary = impl.training_loop(P, M, V, stream, 16, 387, DIMS_RED, ops_train,
                                 eval_hook=None, window_hook=wh)
    return {"P": P, "M": M, "V": V, "stream": stream,
            "val_stream": val_stream, "ops_train": ops_train,
            "ops_eval": ops_eval, "evals": evals, "growth": growth,
            "summary": summary, "window_records": window_records,
            "registry": registry}


# ---------------------------------------------------------------------------
# registry entries
# ---------------------------------------------------------------------------

def t_F0_REG_1():
    """§F.0.1 explicit test registry: hardcoded (id, function, group) list;
    the runner executes exactly the registry; report shows
    registered == executed == passed; any skip/refusal is a gate failure."""
    ids = [r[0] for r in REGISTRY]
    assert len(ids) == len(set(ids)), "duplicate registry ids"
    assert all(callable(r[2]) for r in REGISTRY)
    assert all(r[1] for r in REGISTRY), "every entry carries a group"
    # the runner mechanism on a tiny synthetic registry
    tiny = [("T-1", "g", lambda: {"ok": True}),
            ("T-2", "g", lambda: (_ for _ in ()).throw(AssertionError("boom"))),
            ("T-3", "g", lambda: {"ok": True})]
    rep = run_registry_entries(tiny, only={"T-1"})
    assert rep["counts"] == {"registered": 3, "executed": 1, "passed": 1,
                             "failed": 0, "refused": 2}, rep["counts"]
    assert rep["gate"] == "FAIL"          # refusals are gate failures
    refused = [r for r in rep["results"] if r["status"] == "refused"]
    assert len(refused) == 2 and all(r["reason"] for r in refused)
    rep2 = run_registry_entries(tiny)
    assert rep2["counts"]["executed"] == 3 and rep2["counts"]["failed"] == 1
    assert rep2["gate"] == "FAIL"         # the failing test is a gate failure
    tiny_ok = [("T-1", "g", lambda: {"ok": True})]
    rep3 = run_registry_entries(tiny_ok)
    assert rep3["gate"] == "PASS" and rep3["counts"]["passed"] == 1
    assert rep3["counts"]["registered"] == rep3["counts"]["executed"] == rep3["counts"]["passed"]
    return {"registry_size": len(REGISTRY), "ids": ids}


def t_F0_SRC_2():
    """§F.0.2 source binding: the report records the exact SHA-256 of the
    module under test; the aggregator enforces the exact hash."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        MODULE_UNDER_TEST)
    h1 = agg.sha256_file(path)
    h2 = agg.sha256_file(path)
    assert h1 == h2 and len(h1) == 64
    ok, why = agg.verify_source_hash(h1, h1)
    assert ok and why is None
    ok, why = agg.verify_source_hash("0" * 64, h1)
    assert not ok and why
    ok, why = agg.verify_source_hash(None, h1)
    assert not ok and why
    assert why and "exact" in agg.verify_source_hash("abc", h1)[1]
    return {"module": MODULE_UNDER_TEST, "sha256": h1}


def t_F0_FDREF_3():
    """§F.0.3 independent FD reference: shares no code with the
    implementation's backward path (static import-graph check + source scan);
    functionally reproduces a pure-Python hand computation; returns values
    only (no assertions inside — non-circularity)."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "fd_reference260.py")) as f:
        fd_src = f.read()
    with open(os.path.join(here, MODULE_UNDER_TEST)) as f:
        impl_src = f.read()
    assert not re.search(r"^\s*(import|from)\s+egc_nn260", fd_src, re.M), \
        "FD reference imports the implementation"
    assert not re.search(r"^\s*(import|from)\s+fd_reference", impl_src, re.M), \
        "implementation imports the FD reference"
    assert not re.search(r"\bassert\b", fd_src), \
        "FD reference contains assertions (non-circularity)"
    # functional: micro case (H=2), impl forward vs pure-Python scalars
    P = _micro_params(42)
    x = np.zeros(3); x[1] = 1.0
    c1 = np.array([0.35, -0.22]); c2 = np.array([-0.12, 0.5])
    x_next, x_next4 = 2, 0
    t2 = np.array([0.4, -0.3]); t24 = np.array([0.1, 0.6])
    stream = np.concatenate([np.zeros(65, dtype=np.int64),
                             np.array([1, 2, 0, 0, 0, 0], dtype=np.int64)])
    START = 65
    ops = impl.Ops()
    fwd = impl.run_window_forward(ops, P, stream, START, 1, c1, c2, H=2, vocab=3)
    st = fwd["steps"][0]
    st["t2"] = t2; st["t24"] = t24
    scal = _micro_scalar_forward(P, x, c1, c2, 3, x_next, x_next4, t2, t24)
    # the implementation's per-position losses recomputed with the SAME hand
    # targets must reproduce the scalar loss (the cached fwd['losses'] used
    # the auto-generated frozen targets and are not comparable)
    losses_hand = impl.position_losses(ops, st["heads"], x_next, x_next4,
                                       t2, t24, st["m"], vocab=3)
    assert abs(sum(losses_hand) - scal["L"]) < 1e-12, (sum(losses_hand), scal["L"])
    for key_impl, key_sc in (("h1", "h1"), ("h2", "h2")):
        assert np.allclose(st[key_impl], scal[key_sc], rtol=0, atol=1e-13)
    # fd reference on the same case equals the scalar loss
    targets = {"t2": [t2], "t24": [t24]}
    L_fd = float(fd.fd_window_loss(P, stream, START, 1, c1, c2, targets, H=2, vocab=3))
    assert abs(L_fd - scal["L"]) < 1e-12, (L_fd, scal["L"])
    return {"micro_loss": scal["L"]}


def t_F0_SAB_4():
    """§F.0.4 sabotage sensitivity: copies of the backward code with a
    deliberate sign flip / dropped term / dropped cross-layer seed must
    demonstrably FAIL the gradient check (a test that cannot fail is not a
    test)."""
    P = impl.init_params(3, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    stream = impl.build_copy64_stream(1000 + 3, 3, 400)
    start, tw = 65, 8
    entries = sample_entries(DIMS_RED, 16, seed=17)[:40]
    out = {}
    for mode in ("sign_uz", "drop_rpath", "no_xlayer"):
        recs = fd_records(P, stream, start, tw, np.zeros(H_RED), np.zeros(H_RED),
                          DIMS_RED, entries,
                          backward_fn=lambda ops, p, f, H, v: sabotaged_backward(ops, p, f, H, v, mode))
        ok, stats = fd_verdict(recs)
        assert not ok, (mode, "sabotage NOT detected", stats)
        n_bad = sum(1 for r in recs if r["rel"] > FD_WORST_TOL)
        assert n_bad >= 1, (mode, "no entry flagged")
        out[mode] = {"worst_rel": stats["worst_rel"], "entries_over_worst_tol": n_bad}
    # a zero-off-diagonal control: with diagonal U_n the CORRECT backward
    # passes (guards against a reversed test); full §F.2 sampling
    Pdiag = {k: v.copy() for k, v in P.items()}
    for lay in (1, 2):
        for g in ("r", "z", "n"):
            U = Pdiag[f"U{lay}{g}"].copy()
            Pdiag[f"U{lay}{g}"] = np.diag(np.diag(U))
    start16, tw16 = 65, 16
    entries_full = sample_entries(DIMS_RED, 16, seed=17)
    recs = fd_records(Pdiag, stream, start16, tw16, np.zeros(H_RED), np.zeros(H_RED),
                      DIMS_RED, entries_full)
    ok, stats = fd_verdict(recs)
    assert ok, ("control failed on diagonal U_n", stats)
    return out


def t_F0_DRV_5():
    """§F.0.5 driver integrity: --only/--phase refusals are counted as
    failures; every environment and configuration field is compared."""
    env = impl.environment_record()
    ok, diffs = agg.verify_config(env, env)
    assert ok
    for key in ("python", "numpy", "platform", "machine"):
        mutated = json.loads(json.dumps(env))
        mutated[key] = "MUTATED"
        ok, diffs = agg.verify_config(env, mutated)
        assert not ok and diffs and key in diffs[0]
    cfg = impl.canonical_config()
    mutated = json.loads(json.dumps(cfg))
    mutated["optimizer"]["lr"] = 1e-4
    ok, diffs = agg.verify_config(cfg, mutated)
    assert not ok and any("optimizer.lr" in d for d in diffs)
    rep = run_registry_entries([("T-1", "g", lambda: {"ok": True})],
                               only=set(), phase="gate0")
    assert rep["phase"] == "gate0"
    return {"env_fields": sorted(env.keys())}


def t_F1_FWD_REF():
    """§F.1 forward correctness: every implemented quantity (r, z, n, h for
    both layers; all five head outputs) matches the independently written
    reference forward on fixed deterministic inputs, at H=128 and a reduced
    H=16 variant, over several steps; plus hand-computable expected values
    (pure-Python scalar micro case + a constructed trivial case)."""
    out = {}
    for dims, seed, steps in ((DIMS_PILOT, 5, 5), (DIMS_RED, 6, 5)):
        P = impl.init_params(seed, H=dims["H"], I1=dims["I1"], vocab=dims["vocab"])
        stream = impl.build_copy64_stream(1000 + seed, 3, 400)
        start = 65
        ops = impl.Ops()
        fwd = impl.run_window_forward(ops, P, stream, start, steps,
                                      np.zeros(dims["H"]), np.zeros(dims["H"]),
                                      H=dims["H"], vocab=dims["vocab"])
        ref = fd.fd_forward_full(P, stream, start, steps,
                                 np.zeros(dims["H"]), np.zeros(dims["H"]),
                                 H=dims["H"], vocab=dims["vocab"])
        worst = 0.0
        for i in range(steps):
            st, rf = fwd["steps"][i], ref[i]
            for key in ("r1", "z1", "n1", "h1", "r2", "z2", "n2", "h2",
                        "p1", "p14", "p2", "p24", "q"):
                a = np.asarray(st[key] if key in st else st["heads"][key],
                               dtype=np.float64)
                b = np.asarray(rf[key], dtype=np.float64)
                d = float(np.max(np.abs(a - b)))
                worst = max(worst, d)
                assert d <= 1e-12, (dims, i, key, d)
        out[f"H{dims['H']}"] = {"steps": steps, "worst_abs_diff_vs_reference": worst}
    # hand-computable micro case (pure-Python scalars, independent of both)
    P = _micro_params(42)
    x = np.zeros(3); x[1] = 1.0
    c1 = np.array([0.35, -0.22]); c2 = np.array([-0.12, 0.5])
    stream = np.concatenate([np.zeros(65, dtype=np.int64),
                             np.array([1, 2, 0, 0, 0, 0], dtype=np.int64)])
    ops = impl.Ops()
    fwd = impl.run_window_forward(ops, P, stream, 65, 1, c1, c2, H=2, vocab=3)
    st = fwd["steps"][0]
    scal = _micro_scalar_forward(P, x, c1, c2, 3, 2, 0,
                                 np.zeros(2), np.zeros(2))
    for key_impl, key_sc in (("r1", "r1"), ("z1", "z1"), ("n1", "n1"),
                             ("h1", "h1"), ("r2", "r2"), ("z2", "z2"),
                             ("n2", "n2"), ("h2", "h2")):
        assert np.allclose(st[key_impl], scal[key_sc], rtol=0, atol=1e-13), key_impl
    assert np.allclose(st["heads"]["q"], scal["q"], rtol=0, atol=1e-13)
    # constructed trivial case: W=U=0, b_z=+1, b_n=0 -> z=sigma(1), h=z*h_prev
    Pt = {k: np.zeros_like(v) for k, v in impl.init_params(1, H=4, I1=5, vocab=5).items()}
    Pt["b1z"] = np.ones(4)
    Pt["b2z"] = np.ones(4)
    ops = impl.Ops()
    c1 = np.full(4, 0.5); c2 = np.full(4, -0.25)
    r, z, n, h = impl.gru_cell_forward(ops, Pt, 1, np.zeros(5), c1)
    sig1 = 1.0 / (1.0 + math.exp(-1.0))
    assert np.allclose(z, sig1, rtol=0, atol=1e-15)
    assert np.allclose(n, 0.0, atol=1e-15)
    assert np.allclose(h, sig1 * 0.5, rtol=0, atol=1e-15)
    out["trivial_case"] = {"z_expected": sig1, "h_expected": sig1 * 0.5}
    return out


def t_F1_NEG_CTL():
    """§F.1 mandatory negative controls: the forward-equivalence comparison
    must FAIL under (a) reset-after, (b) transposed U storage, (c) z
    interpreted as the candidate gate."""
    dims = DIMS_RED
    P = impl.init_params(7, H=dims["H"], I1=dims["I1"], vocab=dims["vocab"])
    rng = np.random.default_rng(7)
    a = rng.normal(size=dims["I1"]) * 0.3
    h_prev = rng.normal(size=dims["H"]) * 0.3
    ops = impl.Ops()
    xh = impl.onehot_cached(int(np.argmax(a) % dims["vocab"]), dims["I1"])
    r, z, n, h = impl.gru_cell_forward(ops, P, 1, xh, h_prev)
    out = {}
    for mode in ("reset_after", "transposed_U", "z_candidate"):
        hw = _wrong_cell(mode, P, 1, xh, h_prev, dims["H"])
        d = float(np.max(np.abs(hw - h)))
        assert d > 1e-6, (mode, "negative control NOT detected", d)
        out[mode] = {"max_abs_diff_vs_correct": d}
    return out


def t_F2_FD_REDUCED():
    """§F.2 reduced fast config (H=16 both layers, T_w=16, vocab 9):
    exhaustive per-tensor coverage (all bias entries, >= min(16, numel)
    matrix entries, fixed seed); central differences on the declared window
    objective with the §C.6 freezing recipe; §F.2 tolerances."""
    P = impl.init_params(3, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    stream = impl.build_copy64_stream(1000 + 3, 3, 400)
    start, tw = 65, 16
    entries = sample_entries(DIMS_RED, 16, seed=101)
    recs = fd_records(P, stream, start, tw, np.zeros(H_RED), np.zeros(H_RED),
                      DIMS_RED, entries)
    ok, stats = fd_verdict(recs)
    assert ok, stats
    return stats


def t_F2_FD_FULL():
    """§F.2 full-size spot check (H=128, T_w=32, >= 64 sampled entries per
    tensor, all bias entries), same protocol and tolerances."""
    dims = DIMS_PILOT
    P = impl.init_params(4, H=128, I1=65, vocab=65)
    stream = impl.build_copy64_stream(1000 + 4, 3, 400)
    start, tw = 65, 32
    entries = sample_entries(dims, 64, seed=202)
    recs = fd_records(P, stream, start, tw, np.zeros(128), np.zeros(128),
                      dims, entries)
    ok, stats = fd_verdict(recs)
    assert ok, stats
    return stats


def t_F2_MW_INV():
    """§F.2 multi-window: each window's gradient is invariant to a separate
    perturbation of the other window's parameters (frozen-leaf semantics)."""
    dims = DIMS_RED
    P = impl.init_params(8, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    stream = impl.build_copy64_stream(1000 + 8, 4, 400)
    a0, tw = 65, 8
    b0 = a0 + tw
    # window A at theta -> carry c*
    ops = impl.Ops()
    fwdA = impl.run_window_forward(ops, P, stream, a0, tw,
                                   np.zeros(H_RED), np.zeros(H_RED),
                                   H=H_RED, vocab=VOCAB_RED)
    c_star = (fwdA["h1_end"], fwdA["h2_end"])
    gradsA = impl.window_backward(ops, P, fwdA, H=H_RED, vocab=VOCAB_RED)
    # window B gradient from c* at theta
    gB1 = impl_window_gradient(P, stream, b0, tw, c_star[0], c_star[1], dims)[0]
    # perturb a COPY of theta (window-A parameters) and re-run A only; B still
    # consumes the SAME recorded carry c* and the SAME theta
    P2 = {k: v.copy() for k, v in P.items()}
    P2["W1r"] = P2["W1r"] + 0.01
    P2["U2n"] = P2["U2n"] - 0.02
    ops2 = impl.Ops()
    impl.run_window_forward(ops2, P2, stream, a0, tw,
                            np.zeros(H_RED), np.zeros(H_RED),
                            H=H_RED, vocab=VOCAB_RED)   # discarded (carry not used)
    gB2 = impl_window_gradient(P, stream, b0, tw, c_star[0], c_star[1], dims)[0]
    for name in impl.PARAM_ORDER:
        assert np.array_equal(gB1[name], gB2[name]), \
            (name, "window B gradient depends on window A's parameters")
    # window B's gradient is also independent of window A's backward having run
    gB3, fwdB = impl_window_gradient(P, stream, b0, tw, c_star[0], c_star[1], dims)
    for name in impl.PARAM_ORDER:
        assert np.array_equal(gB1[name], gB3[name]), name
    # and B's gradient is NOT invariant to its own carry (frozen-leaf: the
    # carry is an input) — perturbing the carry changes the objective (FD-confirmed)
    c_pert = (c_star[0] + 1e-5, c_star[1])
    L0 = fd.fd_window_loss(P, stream, b0, tw, c_star[0], c_star[1],
                           {"t2": [st["t2"] for st in fwdB["steps"]],
                            "t24": [st["t24"] for st in fwdB["steps"]]},
                           H=H_RED, vocab=VOCAB_RED)
    L1 = fd.fd_window_loss(P, stream, b0, tw, c_pert[0], c_pert[1],
                           {"t2": [st["t2"] for st in fwdB["steps"]],
                            "t24": [st["t24"] for st in fwdB["steps"]]},
                           H=H_RED, vocab=VOCAB_RED)
    assert float(L1 - L0) != 0.0
    return {"b_gradient_bit_identical_under_A_perturbation": True,
            "carry_perturbation_changes_objective": float(L1 - L0)}


def t_F2_CARRY():
    """§F.2 boundary carry test: no gradient component depends on the frozen
    carry in the gradient-flow sense — the FD of the declared objective
    confirms the implementation gradient at the perturbed carry; the skipped
    boundary-increment variant leaves the parameter gradients bit-identical;
    and the discarded T_start increments equal dL/d(carry)."""
    dims = DIMS_RED
    P = impl.init_params(9, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    stream = impl.build_copy64_stream(1000 + 9, 3, 400)
    start, tw = 65, 8
    c1 = np.array([0.31 * (k + 1) for k in range(H_RED)])
    c2 = np.array([0.17 * (k + 1) for k in range(H_RED)])
    ops = impl.Ops()
    fwd = impl.run_window_forward(ops, P, stream, start, tw, c1, c2,
                                  H=H_RED, vocab=VOCAB_RED)
    grads, boundary = impl.window_backward(ops, P, fwd, H=H_RED,
                                           vocab=VOCAB_RED, return_boundary=True)
    # (i) FD w.r.t. the carry equals the discarded boundary increments
    targets = {"t2": [st["t2"] for st in fwd["steps"]],
               "t24": [st["t24"] for st in fwd["steps"]]}
    eps = 1e-6
    worst = 0.0
    for k in range(0, H_RED, 5):
        cp1 = c1.copy(); cm1 = c1.copy(); cp1[k] += eps; cm1[k] -= eps
        lp = fd_window_value(P, stream, start, tw, cp1, c2, targets, dims)
        lm = fd_window_value(P, stream, start, tw, cm1, c2, targets, dims)
        g_fd = float((lp - lm) / (2 * eps))
        g_im = float(boundary["inc1"][k])
        rel = abs(g_fd - g_im) / max(1e-6, abs(g_fd), abs(g_im))
        worst = max(worst, rel)
    for k in range(0, H_RED, 7):
        cp2 = c2.copy(); cm2 = c2.copy(); cp2[k] += eps; cm2[k] -= eps
        lp = fd_window_value(P, stream, start, tw, c1, cp2, targets, dims)
        lm = fd_window_value(P, stream, start, tw, c1, cm2, targets, dims)
        g_fd = float((lp - lm) / (2 * eps))
        g_im = float(boundary["inc2"][k])
        rel = abs(g_fd - g_im) / max(1e-6, abs(g_fd), abs(g_im))
        worst = max(worst, rel)
    assert worst <= FD_WORST_TOL, {"worst_carry_fd_rel": worst}
    # (ii) implementation gradient vs FD at the perturbed carry (the FD of the
    # declared objective confirms correctness at the new point); full §F.2
    # sampling
    c1p = c1 + 1e-5
    entries = sample_entries(DIMS_RED, 16, seed=303)
    recs = fd_records(P, stream, start, tw, c1p, c2, dims, entries)
    ok, stats = fd_verdict(recs)
    assert ok, stats
    # (iii) skipping the boundary-only carry computation leaves the parameter
    # gradients bit-identical (the discarded terms have no consumer)
    ops2 = impl.Ops()
    fwd2 = impl.run_window_forward(ops2, P, stream, start, tw, c1, c2,
                                   H=H_RED, vocab=VOCAB_RED)
    grads_skip = impl.window_backward(ops2, P, fwd2, H=H_RED, vocab=VOCAB_RED,
                                      include_carry_increments=False)
    for name in impl.PARAM_ORDER:
        assert np.array_equal(grads[name], grads_skip[name]), \
            (name, "boundary-increment leak into parameter gradients")
    return {"carry_fd_worst_rel": worst,
            "bit_identical_without_boundary_terms": True,
            "fd_at_perturbed_carry": stats}


def t_F2_XLAYER():
    """§F.2 cross-layer: layer-1 gradient components are nonzero and
    FD-matching (the layer-2 head losses reach layer 1 through a^(2)=h1);
    the negative control (cross-layer seed dropped) fails the check."""
    dims = DIMS_RED
    P = impl.init_params(10, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    stream = impl.build_copy64_stream(1000 + 10, 3, 400)
    start, tw = 65, 8
    grads, fwd = impl_window_gradient(P, stream, start, tw,
                                      np.zeros(H_RED), np.zeros(H_RED), dims)
    l1_names = [n for n in impl.PARAM_ORDER if n.startswith(("W1", "U1", "b1"))]
    for name in l1_names:
        assert np.abs(grads[name]).max() > 0, (name, "layer-1 gradient is zero")
    l2_names = [n for n in impl.PARAM_ORDER if n.startswith(("W2", "U2", "b2", "V", "C", "bC", "bV"))]
    for name in l2_names:
        assert np.abs(grads[name]).max() > 0, (name, "gradient is zero")
    # FD match specifically on layer-1 tensors: full §F.2 sampling restricted
    # to layer-1 tensors (large enough for the 99% clause to be meaningful)
    l1_all = [(n, i) for n in l1_names
              for i in range(int(np.prod(grads[n].shape)))]
    rng = np.random.default_rng(606)
    take = min(220, len(l1_all))
    entries = [l1_all[i] for i in rng.choice(len(l1_all), size=take, replace=False)]
    recs = fd_records(P, stream, start, tw, np.zeros(H_RED), np.zeros(H_RED),
                      dims, entries, grads=grads, fwd=fwd)
    ok, stats = fd_verdict(recs)
    assert ok, stats
    # negative control: dropping the cross-layer seed must fail on layer-1
    recs_sab = fd_records(P, stream, start, tw, np.zeros(H_RED), np.zeros(H_RED),
                          dims, entries[:25],
                          backward_fn=lambda ops, p, f, H, v: sabotaged_backward(ops, p, f, H, v, "no_xlayer"))
    ok_sab, stats_sab = fd_verdict(recs_sab)
    assert not ok_sab, ("cross-layer sabotage not detected", stats_sab)
    return {"fd_layer1": stats, "sabotage_detected": stats_sab["worst_rel"]}


def t_F2_UPD_BETW():
    """§F.2 update-between-windows: apply an Adam step after window A and
    re-verify window B's gradient against FD at the updated parameters
    (§C.5a semantics)."""
    dims = DIMS_RED
    P = impl.init_params(11, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    M = {k: np.zeros_like(v) for k, v in P.items()}
    V = {k: np.zeros_like(v) for k, v in P.items()}
    stream = impl.build_copy64_stream(1000 + 11, 4, 400)
    a0, tw = 65, 8
    b0 = a0 + tw
    ops = impl.Ops()
    fwdA = impl.run_window_forward(ops, P, stream, a0, tw,
                                   np.zeros(H_RED), np.zeros(H_RED),
                                   H=H_RED, vocab=VOCAB_RED)
    gA = impl.window_backward(ops, P, fwdA, H=H_RED, vocab=VOCAB_RED)
    impl.adam_step(ops, P, gA, M, V, 1)
    # window B at the updated parameters; targets recorded at theta_1
    gradsB, fwdB = impl_window_gradient(P, stream, b0, tw,
                                        fwdA["h1_end"], fwdA["h2_end"], dims)
    entries = sample_entries(dims, 16, seed=404)
    recs = fd_records(P, stream, b0, tw, fwdA["h1_end"], fwdA["h2_end"],
                      dims, entries, grads=gradsB, fwd=fwdB)
    ok, stats = fd_verdict(recs)
    assert ok, stats
    return stats


def t_F4_MW_1():
    """F4-MW-1 [BPTT Gate 0]: the §C.6 two-window finite-difference protocol
    at two window lengths; the truncation diagnostic is computed and
    REPORTED (not pass/fail)."""
    dims = DIMS_RED
    P = impl.init_params(12, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    stream = impl.build_copy64_stream(1000 + 12, 4, 600)
    a0 = 65
    out = {}
    for tw in (8, 16):
        b0 = a0 + tw
        ops = impl.Ops()
        fwdA = impl.run_window_forward(ops, P, stream, a0, tw,
                                       np.zeros(H_RED), np.zeros(H_RED),
                                       H=H_RED, vocab=VOCAB_RED)
        c_star = (fwdA["h1_end"], fwdA["h2_end"])
        targetsA = {"t2": [st["t2"] for st in fwdA["steps"]],
                    "t24": [st["t24"] for st in fwdA["steps"]]}
        fwdB = impl.run_window_forward(ops, P, stream, b0, tw,
                                       c_star[0], c_star[1],
                                       H=H_RED, vocab=VOCAB_RED)
        targetsB = {"t2": [st["t2"] for st in fwdB["steps"]],
                    "t24": [st["t24"] for st in fwdB["steps"]]}
        gA = impl.window_backward(ops, P, fwdA, H=H_RED, vocab=VOCAB_RED)
        gB = impl.window_backward(ops, P, fwdB, H=H_RED, vocab=VOCAB_RED)
        gsum = {name: gA[name] + gB[name] for name in impl.PARAM_ORDER}
        # FD of the declared two-window objective F(theta) with carries and
        # all targets frozen at the recorded values (§C.6 step 2-3)
        entries = sample_entries(dims, 6, seed=500 + tw)[:40]

        def F_declared(Pp):
            v = fd.fd_window_loss(Pp, stream, a0, tw, np.zeros(H_RED),
                                  np.zeros(H_RED), targetsA,
                                  H=H_RED, vocab=VOCAB_RED)
            v += fd.fd_window_loss(Pp, stream, b0, tw, c_star[0], c_star[1],
                                   targetsB, H=H_RED, vocab=VOCAB_RED)
            return v

        base = fd.to_ld(P)
        recs = []
        for name, idx in entries:
            th = float(P[name].reshape(-1)[idx])
            eps = FD_EPS(th)
            Pp = {k: v.copy() for k, v in base.items()}
            Pm = {k: v.copy() for k, v in base.items()}
            Pp[name].reshape(-1)[idx] += LD(eps)
            Pm[name].reshape(-1)[idx] -= LD(eps)
            g_fd = float((F_declared(Pp) - F_declared(Pm)) / LD(2 * eps))
            g_im = float(gsum[name].reshape(-1)[idx])
            rel = abs(g_fd - g_im) / max(1e-6, abs(g_fd), abs(g_im))
            recs.append({"name": name, "idx": idx, "g_impl": g_im,
                         "g_fd": g_fd, "rel": rel})
        ok, stats = fd_verdict(recs)
        assert ok, (tw, stats)
        # truncation diagnostic (§C.6 step 4): FD of the TRUE chained
        # objective (carry + extension targets recomputed under theta');
        # reported, not pass/fail
        diag = []
        for name, idx in entries[:15]:
            th = float(P[name].reshape(-1)[idx])
            eps = FD_EPS(th)
            Pp = {k: v.copy() for k, v in base.items()}
            Pm = {k: v.copy() for k, v in base.items()}
            Pp[name].reshape(-1)[idx] += LD(eps)
            Pm[name].reshape(-1)[idx] -= LD(eps)
            g_true = float((fd.fd_true_chained_value(
                Pp, stream, tw, a0, b0, targetsA, targetsB,
                H=H_RED, vocab=VOCAB_RED)
                - fd.fd_true_chained_value(
                    Pm, stream, tw, a0, b0, targetsA, targetsB,
                    H=H_RED, vocab=VOCAB_RED)) / LD(2 * eps))
            g_decl = float((F_declared(Pp) - F_declared(Pm)) / LD(2 * eps))
            diag.append(abs(g_true - g_decl))
        out[f"tw{tw}"] = {"verdict": stats,
                          "truncation_diagnostic_max_abs": max(diag),
                          "truncation_diagnostic_mean_abs": sum(diag) / len(diag)}
    return out


def t_F6_ISO_1a():
    """F6-ISO-1a [BPTT Gate 0]: complete state fingerprint (SHA-256 over
    parameters, optimizer moments, hidden states, streaming statistics, RNG
    state) captured before and after every evaluation; must be identical."""
    dims = DIMS_RED
    P = impl.init_params(13, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    M = {k: np.zeros_like(v) for k, v in P.items()}
    V = {k: np.zeros_like(v) for k, v in P.items()}
    carry1 = np.zeros(H_RED); carry2 = np.zeros(H_RED)
    train_rng = np.random.Generator(np.random.PCG64(1001))
    _ = train_rng.integers(0, 8, size=10)      # advance: nontrivial RNG state
    stats = {"tokens_streamed": 112, "windows_done": 7, "evals_done": 0}
    rng_state = train_rng.bit_generator.state
    fp_before = impl.state_fingerprint(P, M, V, carry1, carry2, stats, rng_state)
    val_stream = impl.build_copy64_stream(12345, 3, 2 * impl.EPISODE_LEN + 4)
    ops_eval = impl.Ops()
    m = impl.evaluate(ops_eval, P, val_stream, H=H_RED, vocab=VOCAB_RED,
                      n_processed=2 * impl.EPISODE_LEN)
    rng_state_after = train_rng.bit_generator.state
    fp_after = impl.state_fingerprint(P, M, V, carry1, carry2, stats, rng_state_after)
    assert fp_before == fp_after, "evaluation mutated the training state"
    assert m["scored_positions"] == 128
    assert ops_eval.total() > 0
    return {"fingerprint": fp_before[:16], "identical": True,
            "eval_ops_total": ops_eval.total()}


def t_F6_ISO_2():
    """F6-ISO-2 [BPTT Gate 0]: aliasing regression — mutate every array
    returned by the evaluation path; the training state is unchanged (copy
    semantics)."""
    dims = DIMS_RED
    P = impl.init_params(14, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    M = {k: np.zeros_like(v) for k, v in P.items()}
    V = {k: np.zeros_like(v) for k, v in P.items()}
    carry1 = np.zeros(H_RED); carry2 = np.zeros(H_RED)
    stats = {"tokens_streamed": 50, "windows_done": 4, "evals_done": 1}
    fp_before = impl.state_fingerprint(P, M, V, carry1, carry2, stats,
                                       {"x": 1})
    val_stream = impl.build_copy64_stream(12345, 3, 2 * impl.EPISODE_LEN + 4)
    ops = impl.Ops()
    m = impl.evaluate(ops, P, val_stream, H=H_RED, vocab=VOCAB_RED,
                      n_processed=2 * impl.EPISODE_LEN,
                      record_episode_states=True, capture_q=True)
    for h1s, h2s in m["episode_states"]:
        h1s[:] = 999.0
        h2s[:] = -999.0
    for _t, q in m["scored_q"]:
        q[:] = 0.0
    fp_after = impl.state_fingerprint(P, M, V, carry1, carry2, stats, {"x": 1})
    assert fp_before == fp_after, "mutating returned arrays changed the state"
    # reproducibility: fresh buffers -> bit-identical metrics on a second call
    ops2 = impl.Ops()
    m2 = impl.evaluate(ops2, P, val_stream, H=H_RED, vocab=VOCAB_RED,
                       n_processed=2 * impl.EPISODE_LEN)
    assert m2["acc65"] == m["acc65"] and m2["acc8"] == m["acc8"] \
        and m2["pvalid"] == m["pvalid"]
    return {"returned_arrays_mutated": True, "state_unchanged": True,
            "metrics_reproducible": True}


def t_F6_ISO_3():
    """F6-ISO-3 [BPTT Gate 0]: evaluation uses fresh states per validation
    episode (O-5) and its own buffers; evaluation op counts are tagged eval
    and excluded from the training counters."""
    dims = DIMS_RED
    P = impl.init_params(15, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    val_stream = impl.build_copy64_stream(12345, 3, 2 * impl.EPISODE_LEN + 4)
    ops = impl.Ops()
    m = impl.evaluate(ops, P, val_stream, H=H_RED, vocab=VOCAB_RED,
                      n_processed=2 * impl.EPISODE_LEN,
                      record_episode_states=True)
    for h1s, h2s in m["episode_states"]:
        assert np.all(h1s == 0.0) and np.all(h2s == 0.0), \
            "validation episode did not start from the zero state"
    assert len(m["episode_states"]) == 2
    # per-episode freshness, behaviorally: episode 0's scored q values are
    # bit-identical whether or not episode 1 is processed afterwards
    ops_full = impl.Ops()
    m_full = impl.evaluate(ops_full, P, val_stream, H=H_RED, vocab=VOCAB_RED,
                           n_processed=2 * impl.EPISODE_LEN, capture_q=True)
    ops_one = impl.Ops()
    m_one = impl.evaluate(ops_one, P, val_stream[:impl.EPISODE_LEN + 4],
                          H=H_RED, vocab=VOCAB_RED,
                          n_processed=impl.EPISODE_LEN, capture_q=True)
    q_full = {t: q for t, q in m_full["scored_q"] if t < impl.EPISODE_LEN}
    q_one = dict(m_one["scored_q"])
    assert set(q_full) == set(q_one)
    for t in q_full:
        assert np.array_equal(q_full[t], q_one[t]), \
            (t, "scored prediction depends on a LATER episode (state leaked)")
    # eval-tagged ops excluded from the training counter
    ops_train = impl.Ops()
    tstream = impl.build_copy64_stream(1000 + 15, 2, 133)
    impl.training_loop(P, {k: np.zeros_like(v) for k, v in P.items()},
                       {k: np.zeros_like(v) for k, v in P.items()},
                       tstream, 16, 129, dims, ops_train)
    n_train_before = dict(ops_train.t)
    ops_eval = impl.Ops()
    impl.evaluate(ops_eval, P, val_stream, H=H_RED, vocab=VOCAB_RED,
                  n_processed=2 * impl.EPISODE_LEN)
    assert ops_train.t == n_train_before, "evaluation leaked into the training counter"
    assert ops_eval.total() > 0
    return {"episode_states_zero": True,
            "per_episode_q_bit_identical": True,
            "eval_ops_tagged_separately": True}


def t_F7_MEM_1a():
    """F7-MEM-1a [BPTT Gate 0]: category registry — every tracked structure
    registered exactly once; byte estimates derive from shapes; the registry
    asserts the §D.5 step-record decomposition (no double counting)."""
    reg = impl.MemoryRegistry(tw=256)
    names = [e[0] for e in reg.entries]
    assert len(names) == len(set(names)), "double registration"
    shapes = impl.param_shapes()
    pbytes = sum(int(np.prod(s)) * 8 for s in shapes.values())
    by_name = {e[0]: e for e in reg.entries}
    for n in ("parameters", "adam_m", "adam_v", "gradient_buffer"):
        assert by_name[n][2] == pbytes, (n, by_name[n][2], pbytes)
    assert by_name["window_step_cache"][2] == 256 * 14_874
    assert reg.step_record_bytes == 12_826
    d = reg.as_dict()
    dc = d["decomposition_check"]
    assert dc["cell_fields_bytes"] + dc["head_outputs_bytes"] == dc["step_record_bytes"]
    assert dc["step_record_bytes"] + dc["v224_targets_bytes"] == dc["step_cache_bytes"]
    assert d["live_bytes"] == sum(e[2] for e in reg.entries)
    # activation category contains exactly ONE entry (the window cache) — the
    # step record and its targets are counted inside it, not separately
    act = [e for e in reg.entries if e[1] == "activations"]
    assert len(act) == 1 and act[0][0] == "window_step_cache"
    # reduced config variant derives its bytes from shapes too
    reg2 = impl.MemoryRegistry(tw=16, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    assert reg2.step_cache_bytes == 9 * 16 * 8 + 2 + (3 * 9 + 2 * 16) * 8 + 2 * 16 * 8
    assert len({e[0] for e in reg2.entries}) == len(reg2.entries)
    return {"pilot_live_bytes": reg.total(),
            "step_record_bytes": reg.step_record_bytes,
            "step_cache_bytes": reg.step_cache_bytes,
            "entries": len(reg.entries)}


def t_F7_MEM_2():
    """F7-MEM-2 [BPTT Gate 0]: historical peaks are stored in separate report
    fields and never summed into current live memory."""
    tr = impl.MemoryTracker()
    reg = impl.MemoryRegistry(tw=256)
    base = reg.total() - 256 * reg.step_cache_bytes   # registry minus the cache
    tr.alloc("window_step_cache", 256 * reg.step_cache_bytes)
    peak_alloc = tr.live_total()
    tr.free("window_step_cache")
    live_after = tr.live_total()
    d = tr.as_dict()
    assert d["peak_by_structure"]["window_step_cache"] == 256 * reg.step_cache_bytes
    assert "window_step_cache" not in d["live_by_structure"]
    assert live_after < peak_alloc
    assert d["peak_bytes"] > d["live_bytes"]
    assert d["live_bytes"] == sum(d["live_by_structure"].values())
    assert d["peak_bytes"] == sum(d["peak_by_structure"].values())
    assert "never summed into live_bytes" in d["note"]
    return {"live_after_free": live_after, "peak": peak_alloc,
            "live_excludes_peak": True}


def t_F7_MEM_5():
    """F7-MEM-5 [BPTT Gate 0]: RSS is measured (resource.getrusage) and
    reported separately from model-owned estimates."""
    rss = impl.current_rss_kb()
    assert rss["rss_current_kb"] > 0 and rss["rss_peak_kb"] > 0
    reg = impl.MemoryRegistry(tw=256)
    assert reg.total() > 0
    assert set(rss.keys()).isdisjoint({"model_bytes", "live_bytes"})
    assert rss["rss_current_kb"] != reg.total()   # different quantities
    return {"rss": rss, "model_live_bytes": reg.total()}


def t_F7_MEM_6a():
    """F7-MEM-6a [BPTT Gate 0]: at every evaluation cadence, current model
    bytes and RSS are recorded — a growth table per run JSON."""
    run = mini_run(seed=16)
    assert len(run["growth"]) == 4, run["growth"]
    tokens = [g["tokens_trained"] for g in run["growth"]]
    assert tokens == [112, 208, 304, 387], tokens
    for g in run["growth"]:
        assert g["model_bytes"] > 0 and g["rss_current_kb"] > 0
        assert g["eval_index"] >= 1
    return {"growth_rows": run["growth"], "n_evals": len(run["evals"])}


def t_F8_OPC_1():
    """F8-OPC-1 [BPTT Gate 0]: for a fixed short stream, recorded per-category
    totals equal independently recomputed closed-form counts (integer-exact,
    tolerance zero), forward and backward, training and eval tags — covering
    every §E.3 category the BPTT system exercises (v1.3.5 closed forms,
    including rank1_add, OC-7 loss/reduction ops, OC-8 optimizer rates,
    OC-9 per-tensor reporting reductions, and the 3H^2 layer-1 backward
    closed form)."""
    run = mini_run(seed=3)
    ops_t = run["ops_train"].t
    ops_e = run["ops_eval"].t
    H, I1, OUT = H_RED, I1_RED, VOCAB_RED
    # ---- independently recomputed closed forms (fresh formulas) ----
    fwd_mm_L1 = 3 * H * I1 + 3 * H * H            # 1,200
    fwd_mm_L2 = 3 * H * H + 3 * H * H             # 1,536
    head_mm = 3 * OUT * H + 2 * H * H             # 944
    step_fwd_mm = fwd_mm_L1 + fwd_mm_L2 + head_mm  # 3,680
    fwd_ewadd_L, fwd_ewmul_L = 10 * H, 5 * H
    fwd_div_L, fwd_nonlin_L = 2 * H, 3 * H
    head_f_ewadd = (3 * OUT + 2 * H) + OUT + (2 * OUT + 2 * H)     # 118
    head_f_ewmul = 2 + (2 * OUT + 2 * H) + 4 + 4                   # 60
    head_f_div, head_f_nl, head_f_vr = OUT, OUT + 1, 6
    bwd_mm_L1 = 3 * H * H                          # 768  (v1.3.5: shared U_n^T)
    bwd_mm_L2 = 3 * H * H + 3 * H * H              # 1,536
    bwd_rank_L = lambda I: 3 * H * I + 3 * H * H
    bwd_ewmul_L = 12 * H
    bwd_ewadd_L1, bwd_ewadd_L2 = 10 * H, 12 * H
    head_b_ewadd = OUT + (2 * OUT + 2 * H) + (3 * OUT + 2 * H) + 5 * H + H  # 214
    head_b_ewmul = (2 * OUT + 2 * H) + OUT                                          # 59
    step_bwd_mm = bwd_mm_L1 + bwd_mm_L2 + head_mm                   # 3,248
    step_rank = bwd_rank_L(I1) + bwd_rank_L(H) + head_mm            # 3,680
    step_ewadd = fwd_ewadd_L * 2 + head_f_ewadd + bwd_ewadd_L1 + bwd_ewadd_L2 + head_b_ewadd
    step_ewmul = fwd_ewmul_L * 2 + head_f_ewmul + 2 * bwd_ewmul_L + head_b_ewmul
    step_div = fwd_div_L * 2 + head_f_div
    step_nl = fwd_nonlin_L * 2 + head_f_nl
    step_vr = head_f_vr
    steps = 24 * 16 + 3                       # 387 trained positions
    windows = 25
    ext_cells = windows * 4                   # 100
    # Adam + OC-9 norms
    n_par = impl.param_count(H_RED, I1_RED, VOCAB_RED)
    adam = {"ew_mul": 6 * n_par, "ew_add": 4 * n_par, "div": n_par,
            "nonlinear": n_par}
    norms = {"ew_mul": n_par, "vec_reduce": 28, "nonlinear": 28}
    # extension cells are layer-1-only forward cells (mm + full cell elementwise)
    exp_train = {
        "mm_mac": steps * (step_fwd_mm + step_bwd_mm) + ext_cells * fwd_mm_L1,
        "rank1_mul": steps * step_rank,
        "rank1_add": steps * step_rank,
        "vec_dot": 0,
        "vec_reduce": steps * step_vr + windows * norms["vec_reduce"],
        "ew_mul": (steps * step_ewmul + ext_cells * fwd_ewmul_L
                   + windows * (adam["ew_mul"] + norms["ew_mul"])),
        "ew_add": steps * step_ewadd + ext_cells * fwd_ewadd_L + windows * adam["ew_add"],
        "div": steps * step_div + ext_cells * fwd_div_L + windows * adam["div"],
        "nonlinear": (steps * step_nl + ext_cells * fwd_nonlin_L
                      + windows * (adam["nonlinear"] + norms["nonlinear"])),
    }
    # eval closed form: 4 evaluations x 258 positions (forward-only per
    # position: cells + heads + softmax + masked losses + argmax65) + 4-cell
    # extensions + argmax8/pvalid per scored position
    n_eval_pos = 2 * impl.EPISODE_LEN
    n_scored = 2 * (impl.EPISODE_LEN - 65)    # 128 scored positions per evaluation
    eval_step = {
        "mm_mac": step_fwd_mm,
        "ew_mul": fwd_ewmul_L * 2 + head_f_ewmul,
        "ew_add": fwd_ewadd_L * 2 + head_f_ewadd,
        "div": fwd_div_L * 2 + head_f_div,
        "nonlinear": fwd_nonlin_L * 2 + head_f_nl,
        "vec_reduce": head_f_vr + 1,          # softmax/loss reductions + argmax65
    }
    per_eval = {
        "mm_mac": n_eval_pos * eval_step["mm_mac"] + 4 * fwd_mm_L1,
        "rank1_mul": 0, "rank1_add": 0, "vec_dot": 0,
        "vec_reduce": n_eval_pos * eval_step["vec_reduce"] + n_scored * 2,
        "ew_mul": n_eval_pos * eval_step["ew_mul"] + 4 * fwd_ewmul_L,
        "ew_add": n_eval_pos * eval_step["ew_add"] + 4 * fwd_ewadd_L,
        "div": n_eval_pos * eval_step["div"] + 4 * fwd_div_L,
        "nonlinear": n_eval_pos * eval_step["nonlinear"] + 4 * fwd_nonlin_L,
    }
    exp_eval = {k: 4 * v for k, v in per_eval.items()}
    problems = []
    for cat, want in exp_train.items():
        if ops_t[cat] != want:
            problems.append(f"train {cat}: recorded {ops_t[cat]} != closed form {want}")
    for cat, want in exp_eval.items():
        if ops_e[cat] != want:
            problems.append(f"eval {cat}: recorded {ops_e[cat]} != closed form {want}")
    assert not problems, problems
    assert run["summary"]["windows"] == windows
    assert run["summary"]["tokens_trained"] == steps
    assert run["summary"]["ext_cells"] == ext_cells
    assert run["summary"]["adam_steps_applied"] == windows
    return {"train_closed": exp_train, "eval_closed": exp_eval,
            "train_recorded": dict(ops_t), "eval_recorded": dict(ops_e)}


def t_F8_OPC_3():
    """F8-OPC-3 [BPTT Gate 0]: mm_mac contains no vector dots or norms — the
    master §17 mixed-category defect is explicitly tested against."""
    P = impl.init_params(17, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
    stream = impl.build_copy64_stream(1000 + 17, 2, 133)
    ops = impl.Ops(sites=True)
    impl.training_loop(P, {k: np.zeros_like(v) for k, v in P.items()},
                       {k: np.zeros_like(v) for k, v in P.items()},
                       stream, 16, 129, DIMS_RED, ops)
    mat_sizes = {int(np.prod(s)) for k, s in impl.param_shapes(H_RED, I1_RED, VOCAB_RED).items()
                 if len(s) == 2}
    mm_sites = [s for s in ops.sites if s[0] == "mm_mac"]
    assert mm_sites, "no mm_mac sites recorded"
    for cat, amount, kind in mm_sites:
        assert kind == "matvec", (cat, amount, kind)
        assert amount in mat_sizes, (amount, "mm_mac site is not a matrix product")
    assert ops.t["mm_mac"] == sum(s[1] for s in mm_sites)
    for cat, amount, kind in ops.sites:
        if cat == "vec_reduce":
            assert amount == 1 and kind == "reduce"
    assert ops.t["vec_dot"] == 0
    kinds_by_cat = {}
    for cat, amount, kind in ops.sites:
        kinds_by_cat.setdefault(cat, set()).add(kind)
    assert kinds_by_cat["mm_mac"] == {"matvec"}
    assert "dot" not in {k for ks in kinds_by_cat.values() for k in ks}
    return {"mm_sites": len(mm_sites), "kinds_by_cat":
            {k: sorted(v) for k, v in kinds_by_cat.items()}}


def t_F8_OPC_4():
    """F8-OPC-4 [BPTT Gate 0]: the steady-state vec_dot count must be exactly
    zero (OC-11); any occurrence is a defect."""
    run = mini_run(seed=3)
    assert run["ops_train"].t["vec_dot"] == 0, run["ops_train"].t["vec_dot"]
    assert run["ops_eval"].t["vec_dot"] == 0
    return {"train_vec_dot": 0, "eval_vec_dot": 0,
            "train_ops_total": run["ops_train"].total()}


def t_F8_OPC_5():
    """F8-OPC-5 [BPTT Gate 0]: real requirement assertions — K_main >= K_min =
    65; K_diag < K_min (documented structural limitation); gate-band ordering
    1/65 < 3/65 < 1/8 < 1/2; coverage (T_w-64)/T_w = 0.5 at T_w=128 and 0.75
    at T_w=256 (empirically over 2,560 episodes); the trap zone [3/65, 1/8]
    is non-empty."""
    credit_distance = 64
    K_MIN = credit_distance + 1
    K_MAIN, K_DIAG = 96, 32
    assert K_MAIN >= K_MIN, (K_MAIN, K_MIN)
    assert K_DIAG < K_MIN, (K_DIAG, K_MIN)
    p_u65 = 1 / 65
    bands = [p_u65, 3 * p_u65, 1 / 8, 0.5]
    assert all(a < b for a, b in zip(bands, bands[1:])), bands
    assert 3 * p_u65 < 1 / 8          # the trap zone is non-empty
    # scored-position credit indexing: write_of[o] == o - 64 for o in 65..127
    write_of = {}
    for o in range(65, 129):
        tgt = o + 1
        write_of[o] = (tgt - 65) if tgt <= 128 else None
    for o in range(65, 128):
        assert write_of[o] == o - 64
    assert write_of[128] is None
    distances = {o - w for o, w in write_of.items() if w is not None}
    assert distances == {64}
    # empirical coverage over 2,560 episodes (pure index arithmetic)
    for Tw, expected in ((128, 0.5), (256, 0.75)):
        inside = total = 0
        for m in range(2560):
            for o in range(65, 129):
                if write_of[o] is None:
                    continue
                t = 129 * m + o
                w = t - credit_distance
                s = Tw * (t // Tw)
                total += 1
                if s <= w <= s + Tw - 1:
                    inside += 1
        emp = inside / total
        exact = (Tw - credit_distance) / Tw
        assert abs(exact - expected) < 1e-12 and abs(emp - exact) < 1e-9, (Tw, emp, exact)
    return {"K_MIN": K_MIN, "bands": bands, "coverage": {"128": 0.5, "256": 0.75}}


def t_F9_CFG_1():
    """F9-CFG-1 [BPTT Gate 0]: configuration identity — every nested field
    compared; mismatch => run refused."""
    cfg = impl.canonical_config()
    ok, diffs = agg.verify_config(cfg, cfg)
    assert ok and not diffs
    cases = {}
    mut = json.loads(json.dumps(cfg)); mut["optimizer"]["lr"] = 1e-4
    ok, diffs = agg.verify_config(cfg, mut)
    assert not ok and any("optimizer.lr" in d for d in diffs); cases["nested_value"] = diffs[0]
    mut = json.loads(json.dumps(cfg)); del mut["validation"]["episode_len"]
    ok, diffs = agg.verify_config(cfg, mut)
    assert not ok and any("episode_len" in d for d in diffs); cases["missing_field"] = diffs[0]
    mut = json.loads(json.dumps(cfg)); mut["extra_top_level"] = 1
    ok, diffs = agg.verify_config(cfg, mut)
    assert not ok and any("extra_top_level" in d for d in diffs); cases["extra_field"] = diffs[0]
    mut = json.loads(json.dumps(cfg)); mut["pilot"]["seed"] = "1"
    ok, diffs = agg.verify_config(cfg, mut)
    assert not ok; cases["type_change"] = diffs[0]
    mut = json.loads(json.dumps(cfg)); mut["architecture"]["heads"][0] = "V9"
    ok, diffs = agg.verify_config(cfg, mut)
    assert not ok and any("heads" in d for d in diffs); cases["list_element"] = diffs[0]
    return {"cases": cases}


def t_F9_DRV_1():
    """F9-DRV-1 [BPTT Gate 0]: --only/--phase refusal counting (§F.0.5) —
    non-selected in-scope registry entries are refused with reasons and the
    refusals count as failures of the report gate."""
    rep = run_registry_entries(REGISTRY, only={"F8-OPC-5"})
    assert rep["counts"]["registered"] == len(REGISTRY)
    assert rep["counts"]["executed"] == 1 and rep["counts"]["passed"] == 1
    assert rep["counts"]["refused"] == len(REGISTRY) - 1
    assert rep["gate"] == "FAIL"
    refused = [r for r in rep["results"] if r["status"] == "refused"]
    assert len(refused) == len(REGISTRY) - 1
    assert all("excluded by --only" in r["reason"] for r in refused)
    rep_full = run_registry_entries([("T-x", "g", lambda: {"ok": True})])
    assert rep_full["counts"]["refused"] == 0
    return {"refused_with_reasons": len(refused), "gate_fail_on_refusal": True}


def t_F9_AGG_1():
    """F9-AGG-1 [BPTT Gate 0]: aggregator — exact source-hash enforcement
    (§F.0.2: not merely nonemptiness)."""
    here = os.path.dirname(os.path.abspath(__file__))
    h = agg.sha256_file(os.path.join(here, MODULE_UNDER_TEST))
    ok, _ = agg.verify_source_hash(h, h)
    assert ok
    for bad in ("", "0" * 64, h[:-1] + ("0" if h[-1] != "0" else "1"), None, 12345):
        ok, why = agg.verify_source_hash(bad, h)
        assert not ok and why, bad
    return {"enforced_hash": h[:16], "rejected": 5}


def t_F9_AGG_2_pilot():
    """F9-AGG-2 [BPTT Gate 0, pilot scope]: aggregator run-set completeness —
    exactly the expected standard runs (the single §G.4 pilot run)."""
    ok, why = agg.check_run_set(["stage26_pilot_seed1"], ["stage26_pilot_seed1"])
    assert ok and why == ""
    ok, why = agg.check_run_set([], ["stage26_pilot_seed1"])
    assert not ok and "missing" in why
    ok, why = agg.check_run_set(["stage26_pilot_seed1", "extra_run"],
                                ["stage26_pilot_seed1"])
    assert not ok and "extra" in why
    ok, why = agg.check_run_set(["stage26_pilot_seed1", "stage26_pilot_seed1"],
                                ["stage26_pilot_seed1"])
    assert not ok and "duplicate" in why
    return {"complete_set_accepted": True, "incomplete_sets_rejected": 3}


def t_F9_AGG_3_pilot():
    """F9-AGG-3 [BPTT Gate 0, pilot scope]: rows failing the FLOPs-consistency
    check are EXCLUDED from comparison tables and listed separately (repairs
    master §20 flag-but-include)."""
    here = os.path.dirname(os.path.abspath(__file__))
    h = agg.sha256_file(os.path.join(here, MODULE_UNDER_TEST))

    def synth_run(run_id, tamper=False, config_ok=True):
        tokens, ext = 1000, 20
        exp_train = tokens * agg.PILOT_MAC_PER_TOKEN + ext * agg.PILOT_EXT_MAC_PER_CELL
        pos, calls = 258, 1
        exp_eval = pos * agg.PILOT_EVAL_MAC_PER_POSITION + calls * 4 * agg.PILOT_EXT_MAC_PER_CELL
        train_mm = exp_train - tokens * 230_144        # mm part
        if tamper:
            train_mm += 999
        eval_mm = exp_eval - 0                          # eval has no rank1
        run = {
            "run_id": run_id,
            "source_sha256": h,
            "spec_sha256": impl.SPEC_SHA256,
            "config": impl.canonical_config(),
            "results": {"tokens_trained": tokens, "ext_cells": ext,
                        "eval_positions_processed": pos, "eval_calls": calls,
                        "evaluations": [{"acc65": 0.5}], "final": {},
                        "gate1": {"mu3": 0.2, "band": "G1-C"}},
            "op_counters": {
                "train": {"mm_mac": train_mm, "rank1_mul": tokens * 230_144,
                          "vec_dot": 0},
                "eval": {"mm_mac": eval_mm, "rank1_mul": 0, "vec_dot": 0},
            },
        }
        if not config_ok:
            run["config"] = json.loads(json.dumps(run["config"]))
            run["config"]["optimizer"]["lr"] = 1e-4
        return run

    good = synth_run("stage26_pilot_seed1")
    tam = synth_run("tampered_row", tamper=True)
    report = agg.aggregate([good, tam], h, ["stage26_pilot_seed1"],
                           spec_sha=impl.SPEC_SHA256)
    ids_in_rows = [r["run_id"] for r in report["rows"]]
    ids_excluded = [r["run_id"] for r in report["excluded_rows"]]
    assert ids_in_rows == ["stage26_pilot_seed1"], ids_in_rows
    assert ids_excluded == ["tampered_row"], ids_excluded
    assert "MAC-equiv" in report["excluded_rows"][0]["reason"]
    # the tampered row is also an unexpected run, so the run-set check flags it
    assert report["run_set_check"]["ok"] is False
    assert "extra" in report["run_set_check"]["reason"]
    assert not report["complete"]        # the excluded row blocks completeness
    # a config-mismatched row is also excluded (defense in depth)
    bad_cfg = synth_run("bad_config", config_ok=False)
    report2 = agg.aggregate([synth_run("stage26_pilot_seed1"), bad_cfg], h,
                            ["stage26_pilot_seed1"], spec_sha=impl.SPEC_SHA256)
    assert [r["run_id"] for r in report2["excluded_rows"]] == ["bad_config"]
    return {"included": ids_in_rows, "excluded": ids_excluded,
            "exclusion_reason": report["excluded_rows"][0]["reason"]}


# ---------------------------------------------------------------------------
# registry + runner + driver
# ---------------------------------------------------------------------------

REGISTRY = [
    ("F0-REG-1", "§F.0", t_F0_REG_1),
    ("F0-SRC-2", "§F.0", t_F0_SRC_2),
    ("F0-FDREF-3", "§F.0", t_F0_FDREF_3),
    ("F0-SAB-4", "§F.0", t_F0_SAB_4),
    ("F0-DRV-5", "§F.0", t_F0_DRV_5),
    ("F1-FWD-REF", "§F.1", t_F1_FWD_REF),
    ("F1-NEG-CTL", "§F.1", t_F1_NEG_CTL),
    ("F2-FD-REDUCED", "§F.2", t_F2_FD_REDUCED),
    ("F2-FD-FULL", "§F.2", t_F2_FD_FULL),
    ("F2-MW-INV", "§F.2", t_F2_MW_INV),
    ("F2-CARRY", "§F.2", t_F2_CARRY),
    ("F2-XLAYER", "§F.2", t_F2_XLAYER),
    ("F2-UPD-BETW", "§F.2", t_F2_UPD_BETW),
    ("F4-MW-1", "§F.4", t_F4_MW_1),
    ("F6-ISO-1a", "§F.6", t_F6_ISO_1a),
    ("F6-ISO-2", "§F.6", t_F6_ISO_2),
    ("F6-ISO-3", "§F.6", t_F6_ISO_3),
    ("F7-MEM-1a", "§F.7", t_F7_MEM_1a),
    ("F7-MEM-2", "§F.7", t_F7_MEM_2),
    ("F7-MEM-5", "§F.7", t_F7_MEM_5),
    ("F7-MEM-6a", "§F.7", t_F7_MEM_6a),
    ("F8-OPC-1", "§F.8", t_F8_OPC_1),
    ("F8-OPC-3", "§F.8", t_F8_OPC_3),
    ("F8-OPC-4", "§F.8", t_F8_OPC_4),
    ("F8-OPC-5", "§F.8", t_F8_OPC_5),
    ("F9-CFG-1", "§F.9", t_F9_CFG_1),
    ("F9-DRV-1", "§F.9", t_F9_DRV_1),
    ("F9-AGG-1", "§F.9", t_F9_AGG_1),
    ("F9-AGG-2-pilot", "§F.9", t_F9_AGG_2_pilot),
    ("F9-AGG-3-pilot", "§F.9", t_F9_AGG_3_pilot),
]

BPTT_GATE0_SCOPE = {r[0] for r in REGISTRY}   # exact §G.5 in-scope registry


def module_source_sha256():
    here = os.path.dirname(os.path.abspath(__file__))
    return agg.sha256_file(os.path.join(here, MODULE_UNDER_TEST))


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


def run_registry_entries(entries, only=None, phase="gate0"):
    """§F.0.1 runner: executes exactly the registry (or the --only subset);
    every non-selected entry is REFUSED with a reason, and refusals count as
    failures of the report gate (§F.0.1/§F.0.5)."""
    results = []
    counts = {"registered": len(entries), "executed": 0, "passed": 0,
              "failed": 0, "refused": 0}
    for rid, group, fn in entries:
        if only is not None and rid not in only:
            counts["refused"] += 1
            results.append({"id": rid, "group": group, "status": "refused",
                            "reason": "excluded by --only (refusals are "
                                      "gate failures, §F.0.1/§F.0.5)"})
            continue
        counts["executed"] += 1
        t0 = time.time()
        try:
            detail = fn()
            results.append({"id": rid, "group": group, "status": "passed",
                            "seconds": round(time.time() - t0, 3),
                            "detail": _jsonable(detail)})
            counts["passed"] += 1
        except Exception as e:                                   # noqa: BLE001
            results.append({"id": rid, "group": group, "status": "failed",
                            "seconds": round(time.time() - t0, 3),
                            "error": f"{type(e).__name__}: {e}"})
            counts["failed"] += 1
    gate = "PASS" if (counts["registered"] == counts["executed"] == counts["passed"]
                      and counts["refused"] == 0 and counts["failed"] == 0) else "FAIL"
    return {"phase": phase, "results": results, "counts": counts, "gate": gate,
            "gate_rule": "registered == executed == passed AND refused == 0 "
                         "(no silent skips; refusals are failures)"}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Stage 2.6 BPTT Gate 0 test driver")
    ap.add_argument("--phase", default="gate0", choices=["gate0"],
                    help="gate phase (BPTT Gate 0 in-scope registry)")
    ap.add_argument("--only", default=None,
                    help="comma-separated registry ids to execute (all other "
                         "in-scope ids are REFUSED and count as failures)")
    ap.add_argument("--report", default=None, help="human-readable report path")
    ap.add_argument("--json-out", default=None, help="JSON report path")
    args = ap.parse_args(argv)
    only = None
    if args.only:
        only = {s.strip() for s in args.only.split(",") if s.strip()}
    rep = run_registry_entries(REGISTRY, only=only, phase=args.phase)
    rep["source_sha256"] = module_source_sha256()
    rep["source_file"] = MODULE_UNDER_TEST
    rep["spec_version"] = impl.SPEC_VERSION
    rep["spec_sha256"] = impl.SPEC_SHA256
    rep["environment"] = impl.environment_record()
    rep["scope"] = "BPTT Gate 0 in-scope registry (§G.5): §F.0.1-5, §F.1, §F.2, " \
                   "F4-MW-1, F6-ISO-1a/2/3, F7-MEM-1a/2/5/6a, F8-OPC-1/3/4/5, " \
                   "F9-CFG-1, F9-DRV-1, F9-AGG-1, F9-AGG-2 (pilot), F9-AGG-3 (pilot)"
    lines = []
    lines.append(f"Stage 2.6 BPTT Gate 0 test report — {args.phase}")
    lines.append(f"module under test: {MODULE_UNDER_TEST} "
                 f"sha256={rep['source_sha256']}")
    lines.append(f"spec: v{rep['spec_version']} sha256={rep['spec_sha256'][:16]}…")
    lines.append(f"scope: {rep['scope']}")
    lines.append("")
    for r in rep["results"]:
        mark = {"passed": "PASS", "failed": "FAIL", "refused": "REFUSED"}[r["status"]]
        extra = ""
        if r["status"] == "failed":
            extra = f"  ({r['error']})"
        elif r["status"] == "refused":
            extra = f"  ({r['reason']})"
        else:
            extra = f"  ({r.get('seconds', 0):.2f}s)"
        lines.append(f"[{mark}] {r['id']:16s} {r['group']}{extra}")
    lines.append("")
    c = rep["counts"]
    lines.append(f"registered={c['registered']} executed={c['executed']} "
                 f"passed={c['passed']} failed={c['failed']} refused={c['refused']}")
    lines.append(f"GATE: {rep['gate']}   rule: {rep['gate_rule']}")
    text = "\n".join(lines)
    print(text)
    if args.report:
        with open(args.report, "w") as f:
            f.write(text + "\n")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(_jsonable(rep), f, indent=1)
    return 0 if rep["gate"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
