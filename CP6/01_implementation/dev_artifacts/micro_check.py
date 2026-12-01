"""Micro hand-check of the cell backward carried increment (H=2, pure Python)."""
import sys
sys.path.insert(0, "/home/z/my-project/work/bptt_impl")

import numpy as np
import egc_nn260 as impl
import fd_reference260 as fd
import math

H, I1, VOCAB = 2, 3, 3

rng = np.random.default_rng(42)
P = {
    "W1r": rng.normal(size=(H, I1)) * 0.5, "U1r": rng.normal(size=(H, H)) * 0.5,
    "b1r": rng.normal(size=H) * 0.2,
    "W1z": rng.normal(size=(H, I1)) * 0.5, "U1z": rng.normal(size=(H, H)) * 0.5,
    "b1z": np.ones(H),
    "W1n": rng.normal(size=(H, I1)) * 0.5, "U1n": rng.normal(size=(H, H)) * 0.5,
    "b1n": rng.normal(size=H) * 0.2,
    "W2r": rng.normal(size=(H, H)) * 0.5, "U2r": rng.normal(size=(H, H)) * 0.5,
    "b2r": rng.normal(size=H) * 0.2,
    "W2z": rng.normal(size=(H, H)) * 0.5, "U2z": rng.normal(size=(H, H)) * 0.5,
    "b2z": np.ones(H),
    "W2n": rng.normal(size=(H, H)) * 0.5, "U2n": rng.normal(size=(H, H)) * 0.5,
    "b2n": rng.normal(size=H) * 0.2,
    "V1": rng.normal(size=(VOCAB, H)) * 0.5, "bV1": rng.normal(size=VOCAB) * 0.1,
    "V14": rng.normal(size=(VOCAB, H)) * 0.5, "bV14": rng.normal(size=VOCAB) * 0.1,
    "V2": rng.normal(size=(H, H)) * 0.5, "bV2": rng.normal(size=H) * 0.1,
    "V24": rng.normal(size=(H, H)) * 0.5, "bV24": rng.normal(size=H) * 0.1,
    "C": rng.normal(size=(VOCAB, H)) * 0.5, "bC": rng.normal(size=VOCAB) * 0.1,
}

x = np.array([0.0, 0.0, 0.0]); x[1] = 1.0     # token 1
x_next, x_next4 = 2, 0
t2 = np.array([0.4, -0.3]); t24 = np.array([0.1, 0.6])
m = 1.0
c1 = np.array([0.35, -0.22]); c2 = np.array([-0.12, 0.5])

sig = lambda v: 1 / (1 + math.exp(-v))


def scalar_forward(P, x, c1, c2):
    """Pure-Python scalar forward + losses. Returns (L, intermediates)."""
    s1r = [P["W1r"][i] @ x + P["U1r"][i] @ c1 + P["b1r"][i] for i in range(H)]
    r1 = [sig(v) for v in s1r]
    s1z = [P["W1z"][i] @ x + P["U1z"][i] @ c1 + P["b1z"][i] for i in range(H)]
    z1 = [sig(v) for v in s1z]
    s1n = [P["W1n"][i] @ x + sum(P["U1n"][i][k] * r1[k] * c1[k] for k in range(H)) + P["b1n"][i] for i in range(H)]
    n1 = [math.tanh(v) for v in s1n]
    h1 = [(1 - z1[i]) * n1[i] + z1[i] * c1[i] for i in range(H)]
    s2r = [P["W2r"][i] @ h1 + P["U2r"][i] @ c2 + P["b2r"][i] for i in range(H)]
    r2 = [sig(v) for v in s2r]
    s2z = [P["W2z"][i] @ h1 + P["U2z"][i] @ c2 + P["b2z"][i] for i in range(H)]
    z2 = [sig(v) for v in s2z]
    s2n = [P["W2n"][i] @ h1 + sum(P["U2n"][i][k] * r2[k] * c2[k] for k in range(H)) + P["b2n"][i] for i in range(H)]
    n2 = [math.tanh(v) for v in s2n]
    h2 = [(1 - z2[i]) * n2[i] + z2[i] * c2[i] for i in range(H)]
    p1 = [P["V1"][j] @ h1 + P["bV1"][j] for j in range(VOCAB)]
    p14 = [P["V14"][j] @ h1 + P["bV14"][j] for j in range(VOCAB)]
    p2v = [P["V2"][i] @ h2 + P["bV2"][i] for i in range(H)]
    p24v = [P["V24"][i] @ h2 + P["bV24"][i] for i in range(H)]
    lg = [P["C"][j] @ h2 + P["bC"][j] for j in range(VOCAB)]
    mx = max(lg)
    q = [math.exp(v - mx) / sum(math.exp(w - mx) for w in lg) for v in lg]
    L_ce = -math.log(q[x_next])
    L1 = 0.5 * sum((float(np.eye(VOCAB)[x_next][j]) - p1[j]) ** 2 for j in range(VOCAB))
    L14 = 0.5 * sum((float(np.eye(VOCAB)[x_next4][j]) - p14[j]) ** 2 for j in range(VOCAB))
    L2 = 0.5 * sum((t2[i] - p2v[i]) ** 2 for i in range(H))
    L24 = 0.5 * sum((t24[i] - p24v[i]) ** 2 for i in range(H))
    L = m * (L_ce + L1 + L14 + L2 + L24)
    return L, dict(h1=h1, h2=h2, r1=r1, z1=z1, n1=n1, r2=r2, z2=z2, n2=n2,
                   p1=p1, p14=p14, p2=p2v, p24=p24v, q=q)


def scalar_dL_dc1(P, x, c1, c2, eps=1e-7):
    g = np.zeros(H)
    for k in range(H):
        cp = c1.copy(); cp[k] += eps
        cm = c1.copy(); cm[k] -= eps
        Lp, _ = scalar_forward(P, x, cp, c2)
        Lm, _ = scalar_forward(P, x, cm, c2)
        g[k] = (Lp - Lm) / (2 * eps)
    return g


# ---- impl forward/backward on the same micro case ----
# start at 65 so the position is scored (mask = 1), matching the scalar setup
stream = np.concatenate([np.zeros(65, dtype=np.int64), np.array([1, 2, 0, 0, 0, 0], dtype=np.int64)])
START = 65
ops = impl.Ops()
fwd = impl.run_window_forward(ops, P, stream, START, 1, c1, c2, H=H, vocab=VOCAB)
# override the frozen targets with the hand values for a controlled comparison
fwd["steps"][0]["t2"] = t2
fwd["steps"][0]["t24"] = t24
G, bnd = impl.window_backward(ops, P, fwd, H=H, vocab=VOCAB, return_boundary=True)

# impl gradient of L w.r.t. carry1 via FD on the IMPL's own forward is what the
# backward claims: inc1. Compare against scalar-FD of the scalar forward.
g_true = scalar_dL_dc1(P, x, c1, c2)
print("scalar-FD dL/dc1 :", g_true)
print("impl inc1        :", bnd["inc1"])

# also compute the impl-side FD through the fd reference (independent impl)
targets = {"t2": [t2], "t24": [t24]}
for k in range(H):
    cp = c1.copy(); cm = c1.copy(); cp[k] += 1e-7; cm[k] -= 1e-7
    lp = float(fd.fd_window_loss(P, stream, START, 1, cp, c2, targets, H=H, vocab=VOCAB))
    lm = float(fd.fd_window_loss(P, stream, START, 1, cm, c2, targets, H=H, vocab=VOCAB))
    print(f"fd-ref dL/dc1[{k}] = {(lp - lm) / 2e-7: .8f}")

# and the scalar forward loss vs impl loss
L_s, inter = scalar_forward(P, x, c1, c2)
print("scalar L =", L_s, " impl losses =", fwd["losses"], " sum =", sum(fwd["losses"]))
