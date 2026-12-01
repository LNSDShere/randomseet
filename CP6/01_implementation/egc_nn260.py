"""Stage 2.6 — GRU + BPTT implementation (BPTT-first work unit, 2026-11-30).

Module under test for BPTT Gate 0 and the §G.4 Copy-64 pilot.

Implements EXACTLY the approved specification candidate v1.3.5
(`stage26_gru_spec_v1.3.5_revised.md`, SHA-256
d931d3a16a68f1eac46eea347ee5ccdcbc70bc82efdd941d616b9b4e409422f6), the
narrow adjoint-recursion correction of v1.3.4 (the (C.5) n-path carry
term; found by this implementation's own finite-difference checks):

  * §A.2 locked GRU cell (reset-before, keep-gate convention, tanh candidate),
  * §A.3 five heads (V1, V14, V2, V24, C),
  * §A.4 28-tensor parameter list, 231,363 parameters at the pilot size,
  * §B.4 losses and masks on Copy-64 (compute-all-mask-after, §B.6),
  * §C.2-§C.4 adjoint recursion (v1.3.5: the (C.5) n-path carry term is
    r ⊙ (U_n^T ḡn) — diag(r) acts AFTER U_n^T — with the single U_n^T ḡn
    matvec shared between (C.4) and the carry term; the layer-1 input
    adjoint is not computed, v1.3.1),
  * §C.5/§C.5a frozen-leaf TBPTT window/update timeline (D8, D16),
  * D12/D18 Adam (alpha_t form, lr 1e-3, no clipping, D14 discard-and-count),
  * D13 initialization (Xavier-uniform, locked draw order, b_z = +1),
  * D15 float64 everywhere, single-threaded BLAS,
  * §G.1/§G.4 Copy-64 task, metrics acc65/acc8/pvalid (Stage 2.5.2
    definitions: unrestricted 65-class argmax; argmax restricted to the 8
    valid content symbols; probability mass on the valid symbols at scored
    positions), fresh zero state per validation episode (O-5),
    validation stream fixed from Generator(PCG64(12345)) (O-7).

NO EGC code of any kind is implemented here (no event queues, no delayed
updates, no snapshots, no EGC placeholders) — per the owner instruction and
§G.5: the pilot requires no EGC implementation and no EGC test results.

Op accounting follows §E.3 exactly: every arithmetic operation is counted in
the declared categories (mm_mac, rank1_mul, rank1_add, vec_dot, vec_reduce,
ew_mul, ew_add, div, nonlinear); control (indexing, one-hot construction,
masking decisions, scalar reporting bookkeeping) is excluded (OC-10).  The
per-step closed forms of §E.3 are reproduced by construction; test F8-OPC-1
asserts the recorded totals against independently recomputed closed forms.

Loss-value and metric accumulations (window loss sums, acc65/acc8/pvalid
numerators) are reporting bookkeeping, counted as `control` per OC-10 — the
§E.3 tables are complete for the declared computation and contain no such
accumulations.
"""

import hashlib
import json
import math
import os

import numpy as np

# ---------------------------------------------------------------------------
# Declared global configuration (canonical; F9-CFG-1 compares every nested
# field against this object; the pilot refuses to run on any mismatch).
# ---------------------------------------------------------------------------

SPEC_VERSION = "1.3.5"
SPEC_SHA256 = "d931d3a16a68f1eac46eea347ee5ccdcbc70bc82efdd941d616b9b4e409422f6"

OWNER_DECISIONS = {
    "O-8": "approved by owner 2026-11-30: frozen-leaf TBPTT adopted as the new "
           "Stage 2.6 objective; no gradient crosses a 256-token window boundary; "
           "equivalence to Stage 2.5.2 acknowledged UNVERIFIABLE",
    "O-4": "approved by owner 2026-11-30: arbitrary 256-token window alignment",
    "O-5": "approved by owner 2026-11-30: fresh zero hidden state per validation episode",
    "O-7": "approved by owner 2026-11-30: fixed validation seed 12345",
    "O-10": "approved by owner 2026-11-30: keep-gate bias b_z = +1.0",
    "O-12": "approved by owner 2026-11-30: no gradient clipping; invalid "
            "gradients/windows discarded and counted as specified",
}


def canonical_config():
    """Canonical run configuration (every nested field enforced, F9-CFG-1)."""
    return {
        "spec_version": SPEC_VERSION,
        "spec_sha256": SPEC_SHA256,
        "system": "GRU+BPTT (frozen-leaf TBPTT), no EGC",
        "architecture": {
            "layers": 2,
            "H": 128,
            "I1": 65,
            "I2": 128,
            "vocab": 65,
            "n_content": 8,
            "delimiter_id": 8,
            "heads": ["V1", "V14", "V2", "V24", "C"],
            "bias_convention": "joint (one bias per gate)",
            "reset_convention": "reset-before (U_n(r*h_prev))",
            "gate_convention": "z is the keep gate (z=1 carries h_prev)",
            "candidate_activation": "tanh",
            "dtype": "float64",
            "parameter_count": 231363,
        },
        "objective": {
            "type": "frozen-leaf TBPTT (D8, O-8 approved)",
            "tw": 256,
            "lambda_aux": 1.0,
            "losses": {
                "C": "masked cross-entropy (nats), target x[t+1]",
                "V1": "masked 0.5*||onehot65(x[t+1]) - p1||^2",
                "V14": "masked 0.5*||onehot65(x[t+4]) - p14||^2",
                "V2": "masked 0.5*||sg[h1[t+1]] - p2||^2",
                "V24": "masked 0.5*||sg[h1[t+4]] - p24||^2",
            },
            "mask": "m_t = 1 iff (t mod 129) >= 65  (B.5)",
            "aggregation": "compute-all-mask-after (B.6)",
            "lookahead_extension": {"cells": 4, "layer": 1, "rule": "D16"},
            "boundary": "carry-in frozen leaf; no gradient crosses a window boundary",
        },
        "optimizer": {
            "name": "adam",
            "beta1": 0.9,
            "beta2": 0.999,
            "eps": 1e-8,
            "lr": 0.001,
            "equation": "D18 alpha_t form",
            "clipping": None,
            "guards": "D14 discard-and-count (non-finite loss/gradient windows "
                      "skipped and counted)",
        },
        "streams": {
            "train_seed": 1,
            "train_generator": "numpy Generator(PCG64(1001))",
            "train_draw": "integers(0, 8, size=(931, 64)); episodes concatenated; "
                          "truncated to 120004 tokens",
            "train_tokens_materialized": 120004,
            "trained_tokens": 120000,
            "val_seed": 12345,
            "val_generator": "numpy Generator(PCG64(12345))",
            "val_draw": "integers(0, 8, size=(41, 64)); episodes concatenated; "
                        "truncated to 5164 tokens",
            "val_episodes": 40,
            "val_tokens_processed": 5160,
            "val_tokens_materialized": 5164,
            "val_scored_positions": 2560,
            "val_lookahead_note": "4 target-only tokens mirror the D16 training "
                                  "lookahead: the scored position at the final "
                                  "episode's offset 128 targets the next episode's "
                                  "first token (frozen task definition, B.4.3) and "
                                  "the aux heads need h1[t+4] up to stream index 5163",
        },
        "pilot": {
            "seed": 1,
            "eval_cadence_tokens": 15000,
            "eval_cadence_rule": "evaluate after the first window whose end >= "
                                 "15000*k, k=1..8",
            "n_evaluations": 8,
            "windows_expected": 469,
            "budget_tokens": 120000,
        },
        "validation": {
            "fresh_state_per_episode": True,
            "scored_per_episode": 64,
            "episode_len": 129,
        },
        "numerics": {
            "dtype": "float64",
            "blas_threads": 1,
            "op_accounting": "E.3 categories; OC-1..OC-11; control excluded (OC-10)",
        },
        "owner_decisions": dict(OWNER_DECISIONS),
    }


# ---------------------------------------------------------------------------
# Operation counter (§E.3 taxonomy)
# ---------------------------------------------------------------------------

OP_CATEGORIES = ("mm_mac", "rank1_mul", "rank1_add", "vec_dot", "vec_reduce",
                 "ew_mul", "ew_add", "div", "nonlinear")


class Ops:
    """§E.3 operation counter.  Every arithmetic primitive routes through a
    method here so per-category totals are exact by construction.  `sites`
    (optional) records (category, amount, kind) per call for F8-OPC-3."""

    __slots__ = ("t", "sites")

    def __init__(self, sites=False):
        self.t = {c: 0 for c in OP_CATEGORIES}
        self.sites = [] if sites else None

    def _rec(self, cat, amount, kind):
        self.t[cat] += amount
        if self.sites is not None:
            self.sites.append((cat, int(amount), kind))

    # -- dense matrix-vector product: 1 MAC per matrix element (OC-1)
    def mm(self, W, v):
        self._rec("mm_mac", W.size, "matvec")
        return W @ v

    # -- rank-1 outer product
    def r1m(self, a, b):
        out = np.outer(a, b)
        self._rec("rank1_mul", out.size, "outer")
        return out

    # -- rank-1 accumulation into a gradient buffer (OC-5)
    def r1a(self, G, R):
        G += R
        self._rec("rank1_add", R.size, "rank1_accum")
        return G

    # -- elementwise multiply (counted on the result size, broadcast included)
    def mul(self, a, b):
        out = np.multiply(a, b)
        self._rec("ew_mul", out.size, "ew_mul")
        return out

    # -- elementwise add / subtract (ew_add includes subtraction, OC-2/OC-6)
    def add(self, a, b):
        out = np.add(a, b)
        self._rec("ew_add", out.size, "ew_add")
        return out

    def sub(self, a, b):
        out = np.subtract(a, b)
        self._rec("ew_add", out.size, "ew_sub")
        return out

    # -- vector/bias accumulation (OC-5, vector-shaped)
    def eaa(self, G, v):
        G += v
        self._rec("ew_add", v.size, "vec_accum")
        return G

    # -- elementwise division
    def dv(self, a, b):
        out = np.divide(a, b)
        self._rec("div", out.size, "div")
        return out

    # -- nonlinear element application (exp/tanh/log/sqrt)
    def nl(self, f, a):
        out = f(np.asarray(a))
        self._rec("nonlinear", out.size, "nonlinear")
        return out

    # -- reductions (1 per reduction, OC-7/OC-9 convention); numpy scalars are
    #    returned so downstream counted ops see a .size of 1
    def vr_max(self, a):
        self._rec("vec_reduce", 1, "reduce")
        return np.max(a)

    def vr_sum(self, a):
        self._rec("vec_reduce", 1, "reduce")
        return np.sum(a)

    def vr_argmax(self, a):
        self._rec("vec_reduce", 1, "reduce")
        return int(np.argmax(a))

    # -- logistic sigmoid per OC-3: 1 ew_mul (negate) + 1 nonlinear (exp)
    #    + 1 ew_add (+1) + 1 div
    def sigmoid(self, x):
        e = self.nl(np.exp, self.mul(x, -1.0))
        return self.dv(1.0, self.add(e, 1.0))

    def total(self, *cats):
        if not cats:
            return sum(self.t.values())
        return sum(self.t[c] for c in cats)

    def snapshot(self):
        return dict(self.t)


def _finite(x):
    return bool(np.all(np.isfinite(np.asarray(x, dtype=np.float64))))


# ---------------------------------------------------------------------------
# Parameters (§A.4: 28 tensors) and D13 initialization (§G.4 locked draw order)
# ---------------------------------------------------------------------------

PARAM_ORDER = [
    "W1r", "U1r", "b1r", "W1z", "U1z", "b1z", "W1n", "U1n", "b1n",
    "W2r", "U2r", "b2r", "W2z", "U2z", "b2z", "W2n", "U2n", "b2n",
    "V1", "bV1", "V14", "bV14", "V2", "bV2", "V24", "bV24", "C", "bC",
]

# D13/§G.4 locked Xavier-uniform draw order (matrices only; biases not drawn)
INIT_DRAW_ORDER = ["W1r", "U1r", "W1z", "U1z", "W1n", "U1n",
                   "W2r", "U2r", "W2z", "U2z", "W2n", "U2n",
                   "V1", "V14", "V2", "V24", "C"]


def param_shapes(H=128, I1=65, vocab=65):
    """§A.4 shapes, (rows, cols)."""
    return {
        "W1r": (H, I1), "U1r": (H, H), "b1r": (H,),
        "W1z": (H, I1), "U1z": (H, H), "b1z": (H,),
        "W1n": (H, I1), "U1n": (H, H), "b1n": (H,),
        "W2r": (H, H), "U2r": (H, H), "b2r": (H,),
        "W2z": (H, H), "U2z": (H, H), "b2z": (H,),
        "W2n": (H, H), "U2n": (H, H), "b2n": (H,),
        "V1": (vocab, H), "bV1": (vocab,),
        "V14": (vocab, H), "bV14": (vocab,),
        "V2": (H, H), "bV2": (H,),
        "V24": (H, H), "bV24": (H,),
        "C": (vocab, H), "bC": (vocab,),
    }


def init_params(seed, H=128, I1=65, vocab=65):
    """D13 initialization: Generator(PCG64(seed)); Xavier-uniform
    U(+-sqrt(6/(fan_in+fan_out))) drawn in the locked order W1r,U1r,W1z,U1z,
    W1n,U1n, then the layer-2 six, then V1,V14,V2,V24,C; b_z = +1 (no draw),
    b_r = b_n = 0, head biases 0.  fan_in = cols, fan_out = rows."""
    shapes = param_shapes(H, I1, vocab)
    rng = np.random.Generator(np.random.PCG64(seed))
    P = {}
    for name in INIT_DRAW_ORDER:
        rows, cols = shapes[name]
        limit = math.sqrt(6.0 / (cols + rows))
        P[name] = rng.uniform(-limit, limit, size=(rows, cols))
    for name in PARAM_ORDER:
        if name in P:
            continue
        if name.endswith("z"):        # b1z, b2z: keep-gate bias +1.0 (D13, O-10)
            P[name] = np.ones(shapes[name])
        else:                          # b_r, b_n and all head biases: 0
            P[name] = np.zeros(shapes[name])
    assert len(P) == 28
    return P


def param_count(H=128, I1=65, vocab=65):
    shapes = param_shapes(H, I1, vocab)
    return int(sum(int(np.prod(s)) for s in shapes.values()))


def params_hash(P):
    h = hashlib.sha256()
    for name in PARAM_ORDER:
        h.update(name.encode())
        h.update(np.ascontiguousarray(P[name]).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Copy-64 task (§G.1: episodes [64 content | delimiter | 64 content])
# ---------------------------------------------------------------------------

EPISODE_LEN = 129
N_CONTENT = 8
DELIMITER_ID = 8


def build_copy64_stream(seed_offset, n_episodes, take_tokens):
    """Episode stream: content IDs uniform {0..7}, delimiter 8, answer block
    repeats the content.  `seed_offset` implements D15: the training stream
    uses Generator(PCG64(1000+seed)) -> 1001 for seed 1; validation is fixed
    Generator(PCG64(12345)) (O-7)."""
    rng = np.random.Generator(np.random.PCG64(seed_offset))
    content = rng.integers(0, N_CONTENT, size=(n_episodes, 64))
    toks = np.empty((n_episodes, EPISODE_LEN), dtype=np.int64)
    toks[:, :64] = content
    toks[:, 64] = DELIMITER_ID
    toks[:, 65:] = content
    return toks.reshape(-1)[:take_tokens].copy()


def build_train_stream():
    """§G.4/D16: materializes budget+4 = 120,004 tokens from PCG64(1001)."""
    n_episodes = 120004 // EPISODE_LEN + 1     # 931 (the last one truncated)
    return build_copy64_stream(1000 + 1, n_episodes, 120004)


def build_val_stream():
    """§G.4/O-5/O-7: 40 validation episodes (5,160 tokens) from PCG64(12345)
    plus 4 target-only lookahead tokens (5,164 materialized): the scored
    position at the final episode's offset 128 targets the next episode's
    first token, and the aux-head diagnostics need h1[t+4] up to stream
    index 5,163 (mirrors the D16 training lookahead)."""
    return build_copy64_stream(12345, 41, 40 * EPISODE_LEN + 4)


def mask_value(abs_t):
    """(B.5): m_t = 1 iff (t mod 129) >= 65."""
    return 1.0 if (abs_t % EPISODE_LEN) >= 65 else 0.0


_ONEHOT_CACHE = {}


def onehot_cached(token_id, vocab):
    """Control (OC-10): one-hot construction (targets/inputs are constants)."""
    key = (token_id, vocab)
    v = _ONEHOT_CACHE.get(key)
    if v is None:
        v = np.zeros(vocab)
        v[token_id] = 1.0
        _ONEHOT_CACHE[key] = v
    return v


# ---------------------------------------------------------------------------
# Forward pass (§B.1-§B.3, §B.6 compute-all-mask-after)
# ---------------------------------------------------------------------------

def gru_cell_forward(ops, P, layer, a, h_prev):
    """§A.2 (A.1)-(A.4) for layer 1 or 2.  Returns (r, z, n, h)."""
    W_r, U_r, b_r = P[f"W{layer}r"], P[f"U{layer}r"], P[f"b{layer}r"]
    W_z, U_z, b_z = P[f"W{layer}z"], P[f"U{layer}z"], P[f"b{layer}z"]
    W_n, U_n, b_n = P[f"W{layer}n"], P[f"U{layer}n"], P[f"b{layer}n"]
    # s^r = W_r a + U_r h_prev + b_r : 2 mm_mac + 2 ew_add (OC-2)
    s_r = ops.add(ops.add(ops.mm(W_r, a), ops.mm(U_r, h_prev)), b_r)
    r = ops.sigmoid(s_r)                                    # OC-3
    s_z = ops.add(ops.add(ops.mm(W_z, a), ops.mm(U_z, h_prev)), b_z)
    z = ops.sigmoid(s_z)
    # s^n = W_n a + U_n (r ⊙ h_prev) + b_n  (reset applied BEFORE U_n, D1)
    rh = ops.mul(r, h_prev)                                 # ew_mul H
    s_n = ops.add(ops.add(ops.mm(W_n, a), ops.mm(U_n, rh)), b_n)
    n = ops.nl(np.tanh, s_n)                                # nonlinear H
    # h = (1-z) ⊙ n + z ⊙ h_prev   (z is the keep gate, D1)
    z1 = ops.sub(1.0, z)                                    # ew_add H
    zn = ops.mul(z1, n)                                     # ew_mul H
    zh = ops.mul(z, h_prev)                                 # ew_mul H
    h = ops.add(zn, zh)                                     # ew_add H
    return r, z, n, h


def head_forward(ops, P, h1, h2):
    """§A.3 five heads at one position (computed at every position, §B.6)."""
    p1 = ops.add(ops.mm(P["V1"], h1), P["bV1"])
    p14 = ops.add(ops.mm(P["V14"], h1), P["bV14"])
    p2 = ops.add(ops.mm(P["V2"], h2), P["bV2"])
    p24 = ops.add(ops.mm(P["V24"], h2), P["bV24"])
    lg = ops.add(ops.mm(P["C"], h2), P["bC"])
    # softmax (OC-7): max reduce + 65 ew_add + 65 exp + sum reduce + 65 div
    mx = ops.vr_max(lg)
    sh = ops.sub(lg, mx)
    e = ops.nl(np.exp, sh)
    ss = ops.vr_sum(e)
    q = ops.dv(e, ss)
    return {"p1": p1, "p14": p14, "p2": p2, "p24": p24, "q": q}


def position_losses(ops, heads, x_next, x_next4, t2_target, t24_target, m,
                    vocab=65):
    """§B.4 (B.6)-(B.8) per-position losses, compute-all-mask-after (OC-7).
    All targets are stop-gradient constants (D6).  Returns the five masked
    loss values as Python floats (window-loss accumulation is reporting
    bookkeeping, OC-10 control)."""
    # CE: log of the target component (1 nonlinear) + negate (1 ew_mul)
    # + mask (1 ew_mul)
    pc = heads["q"][x_next]
    lC = ops.mul(ops.mul(ops.nl(np.log, pc), -1.0), m)
    # regression: residual (dim ew_add) + squares (dim ew_mul) + 1 vec_reduce
    # + x0.5 (1 ew_mul) + mask (1 ew_mul)
    def reg(p, y):
        res = ops.sub(p, y)
        sq = ops.mul(res, res)
        return ops.mul(ops.mul(ops.vr_sum(sq), 0.5), m)
    l1 = reg(heads["p1"], onehot_cached(x_next, vocab))
    l14 = reg(heads["p14"], onehot_cached(x_next4, vocab))
    l2 = reg(heads["p2"], t2_target)
    l24 = reg(heads["p24"], t24_target)
    return (float(lC), float(l1), float(l14), float(l2), float(l24))


def lookahead_extension(ops, P, h1_last, stream, ext_start, vocab=65):
    """§C.5a step 3 (D16): 4-cell layer-1-only forward extension under the
    same parameters, from the window's end layer-1 state.  Seeds no loss; the
    extension's applications are discarded (only the produced h1 values
    survive as frozen lookahead targets).  Returns the list of 4 h1 vectors."""
    out = []
    h = h1_last
    for i in range(4):
        x = onehot_cached(int(stream[ext_start + i]), vocab)
        _, _, _, h = gru_cell_forward(ops, P, 1, x, h)
        out.append(h)
    return out


def run_window_forward(ops, P, stream, start, tw, carry1, carry2,
                       H=128, vocab=65):
    """§C.5a steps 2-3: window-local forward under the current parameters from
    the frozen carry-in, plus the 4-cell layer-1 lookahead extension.

    Returns dict with:
      steps: per-step records (§D.5 field set + detached V2/V24 targets + the
             five per-step masked loss values)
      losses: window sums per loss term (reporting bookkeeping, OC-10)
      ext_cells: number of extension cell applications (D16 counter)
      h1_end, h2_end: carry-out states (frozen for the next window, step 6)
    """
    steps = []
    h1, h2 = carry1, carry2
    h1_list = []
    for i in range(tw):
        t = start + i
        x = onehot_cached(int(stream[t]), vocab)
        r1, z1, n1, h1_new = gru_cell_forward(ops, P, 1, x, h1)
        r2, z2, n2, h2_new = gru_cell_forward(ops, P, 2, h1_new, h2)
        heads = head_forward(ops, P, h1_new, h2_new)
        steps.append({
            "tok": int(stream[t]), "m": mask_value(t),
            "r1": r1, "z1": z1, "n1": n1, "h1prev": h1, "h1": h1_new,
            "r2": r2, "z2": z2, "n2": n2, "h2prev": h2, "h2": h2_new,
            "heads": heads,
            "x_next": int(stream[t + 1]), "x_next4": int(stream[t + 4]),
            "t2": None, "t24": None,
        })
        h1, h2 = h1_new, h2_new
        h1_list.append(h1)
    # extension (D16): 4 layer-1-only cells under the same parameters
    ext = lookahead_extension(ops, P, h1, stream, start + tw, vocab=vocab)
    ext_cells = 4
    # frozen V2/V24 targets per step (frozen constants, D6/§C.5)
    for i, st in enumerate(steps):
        i2, i4 = i + 1, i + 4
        st["t2"] = h1_list[i2] if i2 < tw else ext[i2 - tw]
        st["t24"] = h1_list[i4] if i4 < tw else ext[i4 - tw]
    # losses (OC-7), compute-all-mask-after, after the targets exist
    sums = [0.0] * 5
    for st in steps:
        losses = position_losses(ops, st["heads"], st["x_next"], st["x_next4"],
                                 st["t2"], st["t24"], st["m"], vocab=vocab)
        st["losses"] = losses
        for k in range(5):
            sums[k] += losses[k]
    return {"steps": steps, "losses": sums, "ext_cells": ext_cells,
            "h1_end": h1, "h2_end": h2}


# ---------------------------------------------------------------------------
# Backward pass (§C.2-§C.4; v1.3.1: the layer-1 input adjoint is NOT computed)
# ---------------------------------------------------------------------------

def cell_backward(ops, P, layer, r, z, n, h_prev, g, a, G,
                  input_adjoint, H=128):
    """(C.2)-(C.9) for one layer at one position.  g is the total upstream
    adjoint at this position; a the layer input (x_t for layer 1, h1_t for
    layer 2).  Returns (carry_increment, input_adjoint or None).  Op counts
    reproduce §E.3's per-step backward table exactly: ew_add 10H (layer 1) /
    12H (layer 2, includes the 2H input-adjoint sum), ew_mul 12H, mm_mac
    4H^2 (+3HI for layer 2), rank1_mul / rank1_add 3HI+3H^2."""
    W_r, U_r = P[f"W{layer}r"], P[f"U{layer}r"]
    W_z, U_z = P[f"W{layer}z"], P[f"U{layer}z"]
    W_n, U_n = P[f"W{layer}n"], P[f"U{layer}n"]
    # ---- adjoint supports (exact §E.3 op structure) ----
    z1 = ops.sub(1.0, z)                                   # ew_add H   (1-z)
    n2 = ops.mul(n, n)                                     # ew_mul H   n^2
    n21 = ops.sub(1.0, n2)                                 # ew_add H   (1-n^2)
    gbn = ops.mul(ops.mul(z1, n21), g)                     # ew_mul 2H  (C.2)
    z1z = ops.mul(z1, z)                                   # ew_mul H   z(1-z)
    hn = ops.sub(h_prev, n)                                # ew_add H   (h_prev-n)
    gbz = ops.mul(ops.mul(hn, z1z), g)                     # ew_mul 2H  (C.3)
    r1m_ = ops.sub(1.0, r)                                 # ew_add H   (1-r)
    rr = ops.mul(r, r1m_)                                  # ew_mul H   r(1-r)
    un_t_gn = ops.mm(U_n.T, gbn)                           # mm H^2
    gbr = ops.mul(ops.mul(rr, h_prev), un_t_gn)            # ew_mul 2H  (C.4)
    # ---- parameter gradients (C.7)-(C.9); OC-4: r ⊙ h_prev recomputed ----
    rh = ops.mul(r, h_prev)                                # ew_mul H (OC-4)
    G[f"W{layer}n"] = ops.r1a(G[f"W{layer}n"], ops.r1m(gbn, a))    # rank1 HI
    G[f"U{layer}n"] = ops.r1a(G[f"U{layer}n"], ops.r1m(gbn, rh))   # rank1 H^2
    G[f"b{layer}n"] = ops.eaa(G[f"b{layer}n"], gbn)                # ew_add H
    G[f"W{layer}z"] = ops.r1a(G[f"W{layer}z"], ops.r1m(gbz, a))
    G[f"U{layer}z"] = ops.r1a(G[f"U{layer}z"], ops.r1m(gbz, h_prev))
    G[f"b{layer}z"] = ops.eaa(G[f"b{layer}z"], gbz)
    G[f"W{layer}r"] = ops.r1a(G[f"W{layer}r"], ops.r1m(gbr, a))
    G[f"U{layer}r"] = ops.r1a(G[f"U{layer}r"], ops.r1m(gbr, h_prev))
    G[f"b{layer}r"] = ops.eaa(G[f"b{layer}r"], gbr)
    # ---- carried adjoint increment (C.5, v1.3.5 corrected form): the n-path
    #      adjoint is diag(r) applied AFTER U_n^T (the transpose of (C.1)'s
    #      n-path term diag(1-z)diag(1-n^2)U_n diag(r)); the SAME U_n^T*gbn
    #      matvec is shared with (C.4)'s gbr.  3 pairwise ew_add (OC-6); the
    #      result is ASSIGNED to g_{t-1} (no further add). ----
    w_n = un_t_gn                                          # mm H^2 (shared)
    zg = ops.mul(z, g)                                     # ew_mul H
    rgw = ops.mul(r, w_n)                                  # ew_mul H
    t2 = ops.mm(U_z.T, gbz)                                # mm H^2
    t3 = ops.mm(U_r.T, gbr)                                # mm H^2
    inc = ops.add(ops.add(ops.add(zg, rgw), t2), t3)       # ew_add 3H
    # ---- input adjoint (C.6): layer 2 only (v1.3.1: layer 1 skips it) ----
    inp = None
    if input_adjoint:
        wa_r = ops.mm(W_r.T, gbr)                          # mm HI
        wa_z = ops.mm(W_z.T, gbz)                          # mm HI
        wa_n = ops.mm(W_n.T, gbn)                          # mm HI
        inp = ops.add(wa_r, ops.add(wa_z, wa_n))           # ew_add 2H
    return inc, inp


def window_backward(ops, P, fwd, H=128, vocab=65,
                    include_carry_increments=True, return_boundary=False):
    """§C.4: descending loop; head seeds -> layer-2 cell backward ->
    cross-layer seed g1 += dL/da2 -> layer-1 cell backward (input adjoint NOT
    computed, v1.3.1).  At t = T_start the carried increments are computed and
    discarded (§C.5).  With `include_carry_increments=False` the boundary-only
    matvecs and sums are skipped instead; the parameter gradients must be
    bit-identical (used by the F2 boundary-carry test).  With
    `return_boundary=True` the discarded T_start increments are also returned
    (they equal dL_W/d(carry-in); used by the F2 boundary-carry test)."""
    steps = fwd["steps"]
    tw = len(steps)
    G = {name: np.zeros_like(P[name]) for name in PARAM_ORDER}
    g1 = np.zeros(H)
    g2 = np.zeros(H)
    boundary = None
    for i in range(tw - 1, -1, -1):
        st = steps[i]
        m = st["m"]
        h1, h2 = st["h1"], st["h2"]
        # ---- head backward (§C.3) + adjoint seeds (§C.4 step 1) ----
        q, p1, p14, p2, p24 = (st["heads"]["q"], st["heads"]["p1"],
                               st["heads"]["p14"], st["heads"]["p2"],
                               st["heads"]["p24"])
        # C head: delta^C = m (q - onehot(x_{t+1})); targets are constants (D6)
        dC = ops.mul(ops.sub(q, onehot_cached(st["x_next"], vocab)), m)
        G["C"] = ops.r1a(G["C"], ops.r1m(dC, h2))
        G["bC"] = ops.eaa(G["bC"], dC)
        g2 = ops.add(g2, ops.mm(P["C"].T, dC))             # seed into g2
        # V1 (target onehot(x_{t+1}); residual recomputed, OC-4)
        res1 = ops.mul(ops.sub(p1, onehot_cached(st["x_next"], vocab)), m)
        G["V1"] = ops.r1a(G["V1"], ops.r1m(res1, h1))
        G["bV1"] = ops.eaa(G["bV1"], res1)
        g1 = ops.add(g1, ops.mm(P["V1"].T, res1))
        # V14 (target onehot(x_{t+4}))
        res14 = ops.mul(ops.sub(p14, onehot_cached(st["x_next4"], vocab)), m)
        G["V14"] = ops.r1a(G["V14"], ops.r1m(res14, h1))
        G["bV14"] = ops.eaa(G["bV14"], res14)
        g1 = ops.add(g1, ops.mm(P["V14"].T, res14))
        # V2 (frozen target t2)
        res2 = ops.mul(ops.sub(p2, st["t2"]), m)
        G["V2"] = ops.r1a(G["V2"], ops.r1m(res2, h2))
        G["bV2"] = ops.eaa(G["bV2"], res2)
        g2 = ops.add(g2, ops.mm(P["V2"].T, res2))
        # V24 (frozen target t24)
        res24 = ops.mul(ops.sub(p24, st["t24"]), m)
        G["V24"] = ops.r1a(G["V24"], ops.r1m(res24, h2))
        G["bV24"] = ops.eaa(G["bV24"], res24)
        g2 = ops.add(g2, ops.mm(P["V24"].T, res24))
        # ---- layer-2 cell backward (a = h1_t); its (C.6) output is required ----
        inc2, inp2 = cell_backward(ops, P, 2, st["r2"], st["z2"], st["n2"],
                                   st["h2prev"], g2, h1, G,
                                   input_adjoint=True, H=H)
        g2_next = inc2                                     # assigned, no add
        # ---- cross-layer seed (§C.4 step 2): g1 += dL/da^(2)_t ----
        g1 = ops.add(g1, inp2)                             # ew_add H
        # ---- layer-1 cell backward (a = x_t); NO input adjoint (v1.3.1) ----
        if (not include_carry_increments) and i == 0:
            _cell_backward_params_only(ops, P, 1, st, g1, G, I=None, H=H,
                                       vocab=vocab)
            inc1 = None
        else:
            a1 = onehot_cached(st["tok"], vocab)
            inc1, _ = cell_backward(ops, P, 1, st["r1"], st["z1"], st["n1"],
                                    st["h1prev"], g1, a1, G,
                                    input_adjoint=False, H=H)
        # assign next adjoints; at i == 0 the increments are discarded (§C.5)
        if i == 0 and return_boundary:
            boundary = {"inc1": inc1, "inc2": inc2}
        g1, g2 = inc1, inc2
    if return_boundary:
        return G, boundary
    return G


def _cell_backward_params_only(ops, P, layer, st, g, G, I, H=128, vocab=65):
    """Bit-identity variant of cell_backward used only by the F2 boundary
    test: computes the same parameter gradients WITHOUT the boundary-only
    carried-increment matvecs/sums (U^T(r*gn), U_z^T, U_r^T and the 3 pairwise
    adds).  The discarded boundary increments have no consumer (§C.4/§C.5), so
    the parameter gradients must be bit-identical to the full backward."""
    r, z, n, h_prev = st[f"r{layer}"], st[f"z{layer}"], st[f"n{layer}"], st[f"h{layer}prev"]
    a = onehot_cached(st["tok"], vocab) if layer == 1 else st["h1"]
    z1 = ops.sub(1.0, z)
    n2 = ops.mul(n, n)
    n21 = ops.sub(1.0, n2)
    gbn = ops.mul(ops.mul(z1, n21), g)
    z1z = ops.mul(z1, z)
    hn = ops.sub(h_prev, n)
    gbz = ops.mul(ops.mul(hn, z1z), g)
    r1m_ = ops.sub(1.0, r)
    rr = ops.mul(r, r1m_)
    un_t_gn = ops.mm(P[f"U{layer}n"].T, gbn)     # still needed by (C.4)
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


# ---------------------------------------------------------------------------
# Adam (D12/D18, alpha_t form) and OC-9 gradient-norm reporting
# ---------------------------------------------------------------------------

def adam_step(ops, P, G, M, V, update_count, beta1=0.9, beta2=0.999, eps=1e-8,
              lr=1e-3):
    """D18 exact declared equation, applied to all 28 tensors (one optimizer
    step per window; the per-tensor update count = number of applied steps)."""
    bc1 = 1.0 - beta1 ** update_count
    bc2 = 1.0 - beta2 ** update_count
    alpha_t = lr * math.sqrt(bc2) / bc1          # control (scalar)
    eps_hat = eps * math.sqrt(bc2)               # control (scalar)
    for name in PARAM_ORDER:
        g, m, v = G[name], M[name], V[name]
        m_new = ops.add(ops.mul(m, beta1), ops.mul(g, 1.0 - beta1))    # 2 mul + 1 add
        gsq = ops.mul(g, g)                                            # mul (g^2 counted)
        v_new = ops.add(ops.mul(v, beta2), ops.mul(gsq, 1.0 - beta2))  # 2 mul + 1 add
        sv = ops.nl(np.sqrt, v_new)                                    # nonlinear
        den = ops.add(sv, eps_hat)                                     # add
        frac = ops.dv(m_new, den)                                      # div
        upd = ops.mul(frac, alpha_t)                                   # mul
        P[name] = ops.sub(P[name], upd)                                # add (theta -=)
        M[name] = m_new
        V[name] = v_new
    return P, M, V


def grad_norms(ops, G):
    """OC-9: per tensor, numel ew_mul (squares) + 1 vec_reduce (sum) +
    1 nonlinear (sqrt) — one reduction per tensor, 28 per window."""
    norms = {}
    for name in PARAM_ORDER:
        sq = ops.mul(G[name], G[name])
        s = ops.vr_sum(sq)
        norms[name] = float(ops.nl(np.sqrt, s))
    return norms


# ---------------------------------------------------------------------------
# Evaluation (§G.4/O-5/O-7): fresh zero state per validation episode,
# metrics acc65 / acc8 / pvalid (Stage 2.5.2 definitions), eval-tagged ops.
# ---------------------------------------------------------------------------

def evaluate(ops, P, val_stream, H=128, vocab=65, n_processed=5160,
             episode_len=EPISODE_LEN, record_episode_states=False,
             capture_q=False):
    """Streaming evaluation from fresh zero states per episode.  All tokens
    are processed; scored positions are t with (t mod 129) >= 65; the target
    of position t is x_{t+1} (the final scored position uses the lookahead
    token materialized after the processed range).  Losses follow the same
    compute-all-mask-after convention as training (diagnostics); the V2/V24
    diagnostic targets are the evaluation pass's own h1 values at t+d, with a
    4-cell layer-1 extension supplying t+d beyond the processed range (D16
    mirror).  Metrics use only q.

    Returns a metrics dict; `episode_states` records the state at each episode
    start (all zero — used by F6-ISO-3); `scored_q` (capture_q=True) holds
    copies of q at the scored positions (for the aliasing test)."""
    h1 = np.zeros(H)
    h2 = np.zeros(H)
    episode_states = [] if record_episode_states else None
    scored_q = [] if capture_q else None
    a65 = a8 = pv = 0.0
    scored = 0
    ce_sum = 0.0
    aux_sums = [0.0] * 4
    h1_all = []
    recs = []
    for t in range(n_processed):
        if t % episode_len == 0:
            # O-5: fresh zero state per validation episode
            h1 = np.zeros(H)
            h2 = np.zeros(H)
            if record_episode_states:
                episode_states.append((h1.copy(), h2.copy()))
        x = onehot_cached(int(val_stream[t]), vocab)
        r1, z1, n1, h1 = gru_cell_forward(ops, P, 1, x, h1)
        r2, z2, n2, h2 = gru_cell_forward(ops, P, 2, h1, h2)
        heads = head_forward(ops, P, h1, h2)
        h1_all.append(h1)
        # §E.3 eval sketch: one argmax vec_reduce per position
        am65 = ops.vr_argmax(heads["q"])
        recs.append({"t": t, "m": mask_value(t), "heads": heads, "am65": am65,
                     "x_next": int(val_stream[t + 1]),
                     "x_next4": int(val_stream[t + 4])})
    # D16-mirror extension for the aux diagnostics (4 layer-1-only cells)
    ext = lookahead_extension(ops, P, h1, val_stream, n_processed, vocab=vocab)
    ext_cells = 4
    # losses (OC-7 diagnostics) — V2/V24 targets are the eval pass's own h1
    for i, rc in enumerate(recs):
        i2, i4 = i + 1, i + 4
        t2 = h1_all[i2] if i2 < n_processed else ext[i2 - n_processed]
        t24 = h1_all[i4] if i4 < n_processed else ext[i4 - n_processed]
        losses = position_losses(ops, rc["heads"], rc["x_next"], rc["x_next4"],
                                 t2, t24, rc["m"], vocab=vocab)
        ce_sum += losses[0]
        for k in range(4):
            aux_sums[k] += losses[k + 1]
        if rc["m"] == 1.0:
            target = rc["x_next"]
            if capture_q:
                scored_q.append((rc["t"], rc["heads"]["q"].copy()))
            a65 += 1.0 if rc["am65"] == target else 0.0
            q8 = rc["heads"]["q"][:N_CONTENT]                   # slicing: control
            am8 = ops.vr_argmax(q8)                             # 1 vec_reduce
            a8 += 1.0 if am8 == target else 0.0
            pv += ops.vr_sum(q8)                                # 1 vec_reduce
            scored += 1
    return {
        "acc65": a65 / scored, "acc8": a8 / scored, "pvalid": pv / scored,
        "scored_positions": scored, "ext_cells": ext_cells,
        "val_ce_sum": ce_sum, "val_aux_sums": aux_sums,
        "episode_states": episode_states, "scored_q": scored_q,
    }


# ---------------------------------------------------------------------------
# Memory registry (F7-MEM-1a), RSS (F7-MEM-5)
# ---------------------------------------------------------------------------

class MemoryRegistry:
    """Every tracked structure registered exactly once; byte estimates derive
    from shapes, never from observation counts (repairs master §18)."""

    def __init__(self, tw, H=128, I1=65, vocab=65, train_tokens=120004,
                 val_tokens=5164):
        self.entries = []          # (name, category, bytes, derivation)
        self._names = set()
        shapes = param_shapes(H, I1, vocab)
        pbytes = sum(int(np.prod(s)) * 8 for s in shapes.values())
        # step-record schema (§D.5): cell fields + head outputs + detached
        # V2/V24 targets.  At the pilot size the declared §D.5 byte figures
        # (9,218 / 3,608 / 12,826 / 14,874) must reproduce exactly.
        cell_fields_bytes = 9 * H * 8 + 2                  # 9 f64 vectors + 2 B token id
        head_out_bytes = (3 * vocab + 2 * H) * 8
        step_record = cell_fields_bytes + head_out_bytes
        step_cache = step_record + 2 * H * 8
        if H == 128 and vocab == 65:
            assert cell_fields_bytes == 9218 and head_out_bytes == 3608
            assert step_record == 12826 and step_cache == 14874
        self.step_record_bytes = step_record
        self.step_cache_bytes = step_cache
        self.add("parameters", "model", pbytes, "28 tensors x 8 B (shapes)")
        self.add("adam_m", "optimizer", pbytes, "28 tensors x 8 B (shapes)")
        self.add("adam_v", "optimizer", pbytes, "28 tensors x 8 B (shapes)")
        self.add("gradient_buffer", "transient", pbytes, "28 tensors x 8 B (shapes)")
        self.add("window_step_cache", "activations", tw * step_cache,
                 f"T_w={tw} x {step_cache} B (D.5 schema: cell {cell_fields_bytes} "
                 f"+ heads {head_out_bytes} + V2/V24 targets {2*H*8})")
        self.add("lookahead_extension", "transient", 4 * 4 * H * 8,
                 "4 layer-1 cells x 4 f64 vectors (r,z,n,h), transient (D16)")
        self.add("train_stream", "data", train_tokens * 8,
                 f"{train_tokens} x int64")
        self.add("val_stream", "data", val_tokens * 8, f"{val_tokens} x int64")
        self.add("window_loss_buffer", "reporting", tw * 5 * 8,
                 "T_w x 5 f64 loss terms per window (reporting)")

    def add(self, name, category, nbytes, derivation):
        if name in self._names:
            raise ValueError(f"double registration: {name}")
        self._names.add(name)
        self.entries.append((name, category, int(nbytes), derivation))

    def total(self, categories=None):
        if categories is None:
            return sum(e[2] for e in self.entries)
        return sum(e[2] for e in self.entries if e[1] in categories)

    def as_dict(self):
        return {
            "entries": [{"name": n, "category": c, "bytes": b, "derivation": d}
                        for n, c, b, d in self.entries],
            "live_bytes": self.total(),
            "step_record_bytes": self.step_record_bytes,
            "step_cache_bytes": self.step_cache_bytes,
            "decomposition_check": {
                "cell_fields_bytes": 9 * 128 * 8 + 2,
                "head_outputs_bytes": (3 * 65 + 2 * 128) * 8,
                "step_record_bytes": 12826,
                "v224_targets_bytes": 2048, "step_cache_bytes": 14874,
            },
        }


class MemoryTracker:
    """F7-MEM-2: current live allocation per tracked structure plus historical
    peaks.  Peaks are stored in separate fields and NEVER summed into the live
    total (repairs master §18: historical peak included in the current total)."""

    def __init__(self):
        self.live = {}
        self.peak = {}

    def alloc(self, name, nbytes):
        self.live[name] = int(nbytes)
        self.peak[name] = max(self.peak.get(name, 0), int(nbytes))

    def free(self, name):
        self.live.pop(name, None)

    def live_total(self):
        return sum(self.live.values())

    def as_dict(self):
        return {
            "live_bytes": self.live_total(),
            "live_by_structure": dict(sorted(self.live.items())),
            "peak_by_structure": {k: int(v) for k, v in sorted(self.peak.items())},
            "peak_bytes": sum(self.peak.values()),
            "note": "peak_* fields are historical maxima, reported separately; "
                    "they are never summed into live_bytes (F7-MEM-2)",
        }


def current_rss_kb():
    """F7-MEM-5: measured RSS, reported separately from model-owned estimates."""
    import resource
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux
    rss_now = 0
    try:
        with open("/proc/self/statm") as f:
            rss_now = int(f.read().split()[1]) * (os.sysconf("SC_PAGE_SIZE") // 1024)
    except OSError:
        pass
    return {"rss_current_kb": rss_now, "rss_peak_kb": int(ru)}


# ---------------------------------------------------------------------------
# State fingerprint (F6-ISO-1a)
# ---------------------------------------------------------------------------

def state_fingerprint(P, M, V, carry1, carry2, stats, rng_state):
    """SHA-256 over the complete BPTT state inventory: parameters, optimizer
    moments, hidden states (training carry), streaming statistics, and the
    training-stream RNG state."""
    h = hashlib.sha256()
    for name in PARAM_ORDER:
        h.update(name.encode())
        h.update(np.ascontiguousarray(P[name]).tobytes())
        h.update(b"m")
        h.update(np.ascontiguousarray(M[name]).tobytes())
        h.update(b"v")
        h.update(np.ascontiguousarray(V[name]).tobytes())
    h.update(b"c1")
    h.update(np.ascontiguousarray(carry1).tobytes())
    h.update(b"c2")
    h.update(np.ascontiguousarray(carry2).tobytes())
    h.update(b"s")
    h.update(json.dumps(stats, sort_keys=True).encode())
    h.update(b"r")
    h.update(json.dumps(rng_state, sort_keys=True, default=str).encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# §C.5a frozen-leaf TBPTT training loop (shared by the §G.4 pilot driver and
# the Gate 0 tests; D14 discard-and-count guards included)
# ---------------------------------------------------------------------------

def training_loop(P, M, V, stream, tw, train_len, dims, ops,
                  eval_hook=None, window_hook=None):
    """Frozen-leaf TBPTT over a tiled stream (§C.5a).

    Windows tile at offsets that are multiples of `tw`; the final partial
    window trains on its actual length so that exactly `train_len` tokens are
    streamed/trained (`train_len = len(stream) - 4` under D16).  Per window:
    forward from the frozen carry-in under the current parameters (step 2),
    4-cell layer-1 lookahead extension (step 3, D16), backward (step 4), OC-9
    gradient norms, and exactly one Adam step (step 5) — skipped and counted
    on a non-finite window loss or gradient (D14).  The carry-out is the
    forward's own end states, produced before the update (step 6).

    `eval_hook(window_index, tokens_trained)` returns True when an evaluation
    is due (it runs OUTSIDE this loop's op counter; the caller performs it
    with eval-tagged ops).  `window_hook(window_index, record)` receives a
    per-window record for reporting.  Returns a summary dict."""
    H = dims["H"]
    carry1 = np.zeros(H)
    carry2 = np.zeros(H)
    windows = 0
    tokens = 0
    discarded_loss = 0
    discarded_grad = 0
    ext_cells = 0
    applied_steps = 0
    update_count = 0
    window_index = 0
    start = 0
    while start < train_len:
        wlen = min(tw, train_len - start)
        fwd = run_window_forward(ops, P, stream, start, wlen, carry1, carry2,
                                 H=H, vocab=dims["vocab"])
        ext_cells += fwd["ext_cells"]
        loss_sum = float(sum(fwd["losses"]))
        skip_reason = None
        if not math.isfinite(loss_sum):
            skip_reason = "nonfinite_loss"
            discarded_loss += 1
            grads = None
        else:
            grads = window_backward(ops, P, fwd, H=H, vocab=dims["vocab"])
            if not all(_finite(g) for g in grads.values()):
                skip_reason = "nonfinite_gradient"
                discarded_grad += 1
                grads = None
        if skip_reason is None:
            norms = grad_norms(ops, grads)
            update_count += 1
            adam_step(ops, P, grads, M, V, update_count,
                      beta1=0.9, beta2=0.999, eps=1e-8, lr=1e-3)
            applied_steps += 1
        else:
            norms = None
        rec = {"window": window_index, "start": start, "length": wlen,
               "losses": fwd["losses"], "loss_sum": loss_sum,
               "grad_norms": norms, "adam_applied": skip_reason is None,
               "skip_reason": skip_reason}
        if window_hook is not None:
            window_hook(rec)
        # carry-out: the forward's own end states (produced before the update)
        carry1, carry2 = fwd["h1_end"], fwd["h2_end"]
        tokens += wlen
        windows += 1
        window_index += 1
        if eval_hook is not None and eval_hook(window_index, tokens):
            pass  # the caller performs the evaluation between windows
        start += tw
    return {"windows": windows, "tokens_trained": tokens,
            "ext_cells": ext_cells, "discarded_loss_windows": discarded_loss,
            "discarded_grad_windows": discarded_grad,
            "adam_steps_applied": applied_steps}


# ---------------------------------------------------------------------------
# Environment record
# ---------------------------------------------------------------------------

def environment_record():
    import platform
    import sys
    blas = {}
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        blas[var] = os.environ.get(var)
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "blas_env": blas,
        "np_longdouble_eps": float(np.finfo(np.longdouble).eps),
        "note": "sandbox execution environment — NOT the target laptop; no "
                "laptop-performance or offline-feasibility claim is made "
                "(spec §E.5, §G.7)",
    }
