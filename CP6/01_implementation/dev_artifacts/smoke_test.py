"""Smoke test: op accounting vs §E.3 closed forms + FD vs implementation gradient."""
import sys
sys.path.insert(0, "/home/z/my-project/work/bptt_impl")

import numpy as np
import egc_nn260 as impl
import fd_reference260 as fd

H_RED, I1_RED, VOCAB_RED = 16, 9, 9

# ---- 1. parameter count at pilot size ----
n = impl.param_count()
assert n == 231363, n
print(f"[ok] param count = {n}")

# ---- 2. per-step op closed forms (single-step window, pilot size) ----
P = impl.init_params(0)
stream = impl.build_copy64_stream(1000 + 1, 3, 400)
# find a start with a scored position: use start=65 (episode offset 65)
start = 65
tw = 1
ops = impl.Ops(sites=True)
fwd = impl.run_window_forward(ops, P, stream, start, tw,
                              np.zeros(128), np.zeros(128))
G = impl.window_backward(ops, P, fwd)

# closed forms for tw=1: forward L1 + L2 + heads, backward L1 + L2 + heads
# (v1.3.5 corrected backward: 3H^2 mm per layer -- U_n^T, U_z^T, U_r^T; the
# U_n^T*gbn matvec is shared between (C.4) and the (C.5) carry term)
cf = {
    "mm_mac": 74112 + 98304 + 57728 + 49152 + 98304 + 57728,
    "ew_add": 1280 + 1280 + 902 + 1280 + 1536 + 1670,
    "ew_mul": 640 + 640 + 396 + 1536 + 1536 + 451,
    "div": 256 + 256 + 65,
    "nonlinear": 384 + 384 + 66,
    "rank1_mul": 74112 + 98304 + 57728,
    "rank1_add": 74112 + 98304 + 57728,
    "vec_reduce": 6,
    "vec_dot": 0,
}
# + extension: 4 layer-1-only cells (mm 74112 each; ew_add 10H; ew_mul 5H; div 2H; nl 3H)
cf["mm_mac"] += 4 * 74112
cf["ew_add"] += 4 * 1280
cf["ew_mul"] += 4 * 640
cf["div"] += 4 * 256
cf["nonlinear"] += 4 * 384
print("recorded :", ops.t)
print("closed   :", cf)
for k, v in cf.items():
    assert ops.t[k] == v, (k, ops.t[k], v)
print("[ok] per-step op closed forms match (tw=1, pilot size, incl. extension)")

# ---- 3. FD vs implementation gradient (reduced config, real scored window) ----
Pr = impl.init_params(3, H=H_RED, I1=I1_RED, vocab=VOCAB_RED)
stream_r = impl.build_copy64_stream(1000 + 3, 3, 400)
tw_r = 8
start_r = 60   # offsets 60..67 -> scored at 65,66,67
ops_r = impl.Ops()
fwd_r = impl.run_window_forward(ops_r, Pr, stream_r, start_r, tw_r,
                                np.zeros(H_RED), np.zeros(H_RED), H=H_RED,
                                vocab=VOCAB_RED)
print("window losses:", [f"{x:.4f}" for x in fwd_r["losses"]])
Gr = impl.window_backward(ops_r, Pr, fwd_r, H=H_RED, vocab=VOCAB_RED)

targets = {"t2": [st["t2"] for st in fwd_r["steps"]],
           "t24": [st["t24"] for st in fwd_r["steps"]]}

def fd_grad(entry, eps):
    Pp = {k: v.copy() for k, v in Pr.items()}
    Pm = {k: v.copy() for k, v in Pr.items()}
    name, idx = entry
    flat_p = Pp[name].reshape(-1)
    flat_m = Pm[name].reshape(-1)
    flat_p[idx] += eps
    flat_m[idx] -= eps
    lp = fd.fd_window_loss(Pp, stream_r, start_r, tw_r,
                           np.zeros(H_RED), np.zeros(H_RED), targets,
                           H=H_RED, vocab=VOCAB_RED)
    lm = fd.fd_window_loss(Pm, stream_r, start_r, tw_r,
                           np.zeros(H_RED), np.zeros(H_RED), targets,
                           H=H_RED, vocab=VOCAB_RED)
    return (lp - lm) / (2 * eps)

rng = np.random.default_rng(7)
shapes = impl.param_shapes(H_RED, I1_RED, VOCAB_RED)
worst = 0.0
checked = 0
for name in impl.PARAM_ORDER:
    numel = int(np.prod(shapes[name]))
    if name.startswith("b"):
        idxs = range(numel)
    else:
        idxs = rng.choice(numel, size=min(8, numel), replace=False)
    for idx in idxs:
        th = Pr[name].reshape(-1)[idx]
        eps = 1e-5 * max(1.0, abs(th))
        g_fd = float(fd_grad((name, idx), eps))
        g_im = float(Gr[name].reshape(-1)[idx])
        rel = abs(g_fd - g_im) / max(1e-6, abs(g_fd), abs(g_im))
        worst = max(worst, rel)
        checked += 1
        if rel > 1e-5:
            print(f"  [warn] {name}[{idx}]: impl={g_im:.6e} fd={g_fd:.6e} rel={rel:.2e}")
print(f"[info] FD smoke: checked={checked}, worst rel err = {worst:.3e}")
print("[ok] smoke test done")
