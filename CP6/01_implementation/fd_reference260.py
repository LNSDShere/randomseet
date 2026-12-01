"""Stage 2.6 — INDEPENDENT finite-difference reference forward (§F.0.3).

This module is a separately written forward evaluation of the declared
frozen-leaf TBPTT window objective (spec v1.3.4, §C.5).  It shares NO code
with the implementation under test (`egc_nn260.py`): no imports, no shared
helpers, its own cell equations, heads, softmax, losses and extension,
written directly from §A.2/§A.3/§B.4/§C.5a.  Test F0-FDREF-3 asserts the
isolation (import-graph check) and the correctness of this reference on a
hand-computed micro-case.

Numerical precision: the reference evaluates the objective in NumPy
`longdouble` (80-bit extended, where available).  The implementation under
test remains float64 (D15); the extended-precision reference keeps the FD
reference's own rounding noise far below the §F.2 verification floor
(1e-6 relative on 99% of entries), so the measured relative errors reflect
the implementation's accuracy rather than reference noise.  This strengthens
the declared check; it does not change the declared objective.

All functions return values only; no assertion lives inside the reference
(non-circularity, master §32).
"""

import math

import numpy as np

LD = np.longdouble


def to_ld(P):
    """Convert a float64 parameter dict to longdouble (exact conversion)."""
    return {k: np.asarray(v, dtype=LD) for k, v in P.items()}


def _sig(x):
    # logistic, written independently of the implementation's OC-3 breakdown
    return 1.0 / (1.0 + np.exp(-x))


def _cell(P_ld, layer, a, h_prev):
    """§A.2 (A.1)-(A.4), written independently (reset-before, keep-gate z)."""
    sr = P_ld[f"W{layer}r"] @ a + P_ld[f"U{layer}r"] @ h_prev + P_ld[f"b{layer}r"]
    r = _sig(sr)
    sz = P_ld[f"W{layer}z"] @ a + P_ld[f"U{layer}z"] @ h_prev + P_ld[f"b{layer}z"]
    z = _sig(sz)
    sn = P_ld[f"W{layer}n"] @ a + P_ld[f"U{layer}n"] @ (r * h_prev) + P_ld[f"b{layer}n"]
    n = np.tanh(sn)
    h = (1.0 - z) * n + z * h_prev
    return r, z, n, h


def _softmax(v):
    e = np.exp(v - np.max(v))
    return e / np.sum(e)


def _head_outputs(P_ld, h1, h2):
    """§A.3 five heads."""
    return {
        "p1": P_ld["V1"] @ h1 + P_ld["bV1"],
        "p14": P_ld["V14"] @ h1 + P_ld["bV14"],
        "p2": P_ld["V2"] @ h2 + P_ld["bV2"],
        "p24": P_ld["V24"] @ h2 + P_ld["bV24"],
        "q": _softmax(P_ld["C"] @ h2 + P_ld["bC"]),
    }


def _mask(abs_t, episode_len=129, scored_from=65):
    """(B.5): m_t = 1 iff (t mod episode_len) >= scored_from."""
    return 1.0 if (abs_t % episode_len) >= scored_from else 0.0


def _onehot(vocab, token_id):
    v = np.zeros(vocab, dtype=LD)
    v[token_id] = 1.0
    return v


def _loss_at(heads, q_target, y1, y14, y2, y24, m):
    """(B.6)-(B.8) at one position: masked CE + lambda_aux * masked 0.5||.||^2.
    Targets are constants (values only; non-circular).  All arithmetic stays
    in longdouble end-to-end (no float64 truncation inside the reference)."""
    lam = LD(1.0)  # lambda_aux (D6)
    ce = -np.log(heads["q"][q_target])
    e1 = y1 - heads["p1"]
    e14 = y14 - heads["p14"]
    e2 = y2 - heads["p2"]
    e24 = y24 - heads["p24"]
    return m * (ce + lam * (LD(0.5) * (e1 @ e1)
                            + LD(0.5) * (e14 @ e14)
                            + LD(0.5) * (e2 @ e2)
                            + LD(0.5) * (e24 @ e24)))


def fd_window_loss(P, tokens, start, tw, carry1, carry2, targets,
                   H=128, vocab=65, episode_len=129, scored_from=65):
    """Declared window objective (§C.5): L_W with the carry-in frozen leaves
    and ALL V2/V24 targets frozen constants supplied by `targets` (dict with
    lists 't2'/'t24' of length tw, recorded at the unperturbed point);
    token targets come from the stream; compute-all-mask-after.

    Returns the objective value as a longdouble scalar."""
    P_ld = to_ld(P)
    h1 = np.asarray(carry1, dtype=LD)
    h2 = np.asarray(carry2, dtype=LD)
    per_pos = []
    for i in range(tw):
        t = start + i
        x = _onehot(vocab, int(tokens[t]))
        _, _, _, h1 = _cell(P_ld, 1, x, h1)
        _, _, _, h2 = _cell(P_ld, 2, h1, h2)
        heads = _head_outputs(P_ld, h1, h2)
        m = _mask(t, episode_len, scored_from)
        y1 = _onehot(vocab, int(tokens[t + 1]))
        y14 = _onehot(vocab, int(tokens[t + 4]))
        y2 = np.asarray(targets["t2"][i], dtype=LD)
        y24 = np.asarray(targets["t24"][i], dtype=LD)
        per_pos.append(_loss_at(heads, int(tokens[t + 1]), y1, y14, y2, y24, m))
    # longdouble pairwise sum keeps the reference's summation error ~1 ulp of
    # the extended format (~1e-19 relative)
    return LD(np.sum(np.asarray(per_pos, dtype=LD)))


def fd_forward_cells(P, tokens, start, n, carry1, carry2, H=128, vocab=65):
    """Independent cell-only forward over n positions (used to recompute the
    chained carry c(theta')).  Returns (h1_list, h2_list, h1_end, h2_end)."""
    P_ld = to_ld(P)
    h1 = np.asarray(carry1, dtype=LD)
    h2 = np.asarray(carry2, dtype=LD)
    h1_list, h2_list = [], []
    for i in range(n):
        x = _onehot(vocab, int(tokens[start + i]))
        _, _, _, h1 = _cell(P_ld, 1, x, h1)
        _, _, _, h2 = _cell(P_ld, 2, h1, h2)
        h1_list.append(h1)
        h2_list.append(h2)
    return h1_list, h2_list, h1, h2


def fd_forward_full(P, tokens, start, n, carry1, carry2, H=128, vocab=65):
    """Independent full forward over n positions: per-position r, z, n, h for
    both layers plus all five head outputs (longdouble).  Used by the §F.1
    forward-equivalence test to compare EVERY implemented quantity against
    the independently written reference."""
    P_ld = to_ld(P)
    h1 = np.asarray(carry1, dtype=LD)
    h2 = np.asarray(carry2, dtype=LD)
    out = []
    for i in range(n):
        x = _onehot(vocab, int(tokens[start + i]))
        r1, z1, n1, h1 = _cell(P_ld, 1, x, h1)
        r2, z2, n2, h2 = _cell(P_ld, 2, h1, h2)
        heads = _head_outputs(P_ld, h1, h2)
        out.append({"r1": r1, "z1": z1, "n1": n1, "h1": h1,
                    "r2": r2, "z2": z2, "n2": n2, "h2": h2, **heads})
    return out


def fd_extension(P, tokens, h1_last, ext_start, vocab=65):
    """Independent 4-cell layer-1-only extension (D16).  Returns 4 h1 vectors
    (longdouble)."""
    P_ld = to_ld(P)
    h = np.asarray(h1_last, dtype=LD)
    out = []
    for i in range(4):
        x = _onehot(vocab, int(tokens[ext_start + i]))
        _, _, _, h = _cell(P_ld, 1, x, h)
        out.append(h)
    return out


def fd_true_chained_value(P, tokens, tw, a_start, b_start,
                          frozen_within_a, frozen_within_b,
                          H=128, vocab=65, episode_len=129, scored_from=65):
    """§C.6 step 4 diagnostic: the TRUE chained two-window value
    L_A(theta'; 0) + L_B(theta'; c(theta')) with the carry and the
    extension-provided lookahead targets recomputed under the given
    parameters.  The within-window V2/V24 targets stay frozen at the recorded
    values (§C.6 step 4 recomputes 'the carry and the lookahead targets' only).

    `frozen_within_a` / `frozen_within_b`: dicts with lists 't2'/'t24' giving
    the recorded within-window targets (entries i2 < tw / i4 < tw are used).

    Returns the value as a longdouble scalar."""
    P_ld = to_ld(P)
    # ---- window A from zero carry, recomputing its extension targets ----
    h1_list_a, h2_list_a, h1_end_a, h2_end_a = fd_forward_cells(
        P, tokens, a_start, tw, np.zeros(H), np.zeros(H), H=H, vocab=vocab)
    ext_a = fd_extension(P, tokens, h1_end_a, a_start + tw, vocab=vocab)
    per_pos_a = []
    for i in range(tw):
        t = a_start + i
        heads = _head_outputs(P_ld, h1_list_a[i], h2_list_a[i])
        m = _mask(t, episode_len, scored_from)
        y1 = _onehot(vocab, int(tokens[t + 1]))
        y14 = _onehot(vocab, int(tokens[t + 4]))
        i2, i4 = i + 1, i + 4
        y2 = np.asarray(frozen_within_a["t2"][i] if i2 < tw else ext_a[i2 - tw],
                        dtype=LD)
        y24 = np.asarray(frozen_within_a["t24"][i] if i4 < tw else ext_a[i4 - tw],
                         dtype=LD)
        per_pos_a.append(_loss_at(heads, int(tokens[t + 1]), y1, y14, y2, y24, m))
    # ---- window B from the recomputed chained carry c(theta') ----
    h1_list_b, h2_list_b, _, _ = fd_forward_cells(
        P, tokens, b_start, tw, h1_end_a, h2_end_a, H=H, vocab=vocab)
    h1_end_b = h1_list_b[-1]
    ext_b = fd_extension(P, tokens, h1_end_b, b_start + tw, vocab=vocab)
    per_pos_b = []
    for i in range(tw):
        t = b_start + i
        heads = _head_outputs(P_ld, h1_list_b[i], h2_list_b[i])
        m = _mask(t, episode_len, scored_from)
        y1 = _onehot(vocab, int(tokens[t + 1]))
        y14 = _onehot(vocab, int(tokens[t + 4]))
        i2, i4 = i + 1, i + 4
        y2 = np.asarray(frozen_within_b["t2"][i] if i2 < tw else ext_b[i2 - tw],
                        dtype=LD)
        y24 = np.asarray(frozen_within_b["t24"][i] if i4 < tw else ext_b[i4 - tw],
                         dtype=LD)
        per_pos_b.append(_loss_at(heads, int(tokens[t + 1]), y1, y14, y2, y24, m))
    return LD(np.sum(np.asarray(per_pos_a + per_pos_b, dtype=LD)))
