#!/usr/bin/env python3
"""Stage 2.6 pre-implementation verification (spec v1.1, 2026-11-30).

Independent parameter-count and design-arithmetic checks for the REVISED
Stage 2.6 GRU specification. This script contains no learning code and is
not part of the experiment implementation. Every number quoted in
stage26_gru_spec.md (v1.1) is recomputed and asserted here so it can be
audited. The only operations performed are integer/float arithmetic on
declared constants; nothing is trained, generated, or measured.

v1.1 changes vs the v1.0 listing:
  * corrected Copy-64 credit-span indexing (K_min = 65, coverage
    (T_w - 64)/T_w) with an exhaustive per-position derivation check;
  * the v1.0 tautological assertion `K >= delay+1 or K < delay+1` is
    replaced by real requirement assertions;
  * complete operation accounting per section E.3 conventions OC-1..OC-11
    (rank1_add, loss/reduction ops, optimizer ops, reporting ops);
  * EGC per-event costs for VP (fast path) and A (with span recompute);
  * Gate-1 band ordering assertions (exhaustive, trap zone non-empty).
"""
import math

H = 128          # hidden dimension, both layers
I1 = 65          # layer-1 input dimension (one-hot token)
I2 = 128         # layer-2 input dimension (layer-1 hidden state)
OUT = 65         # token-space output width of token heads (Stage 2.5.2 convention)
B = 8            # float64 bytes per scalar


def gru_layer_count(I):
    """3 gates x (input matrix + recurrent matrix + joint bias)."""
    per_gate = H * I + H * H + H
    return 3 * per_gate


def head_count(rows, cols):
    return rows * cols + rows


# ---------------------------------------------------------------- parameters
n_L1 = gru_layer_count(I1)
n_L2 = gru_layer_count(I2)
heads = {"V1": (OUT, H), "V14": (OUT, H), "V2": (H, H), "V24": (H, H), "C": (OUT, H)}
n_heads = sum(head_count(r, c) for r, c in heads.values())
n_total = n_L1 + n_L2 + n_heads

assert n_L1 == 74_496, n_L1
assert n_L2 == 98_688, n_L2
assert n_heads == 58_179, n_heads
assert n_total == 231_363, n_total
print(f"[params] L1={n_L1}  L2={n_L2}  heads={n_heads}  GRU={n_L1+n_L2}  TOTAL={n_total}")
print(f"[params] float64 parameter bytes = {n_total * B} ({n_total*B/2**20:.4f} MiB)")
print(f"[params] Adam m+v state bytes    = {2 * n_total * B} ({2*n_total*B/2**20:.4f} MiB)")

# ------------------------------------------------------- Copy-64 task math
L = 64
EP = 2 * L + 1
assert EP == 129
assert 40 * EP == 5160 and 40 * L == 2560
copy_distance = L + 1      # content offset k reappears at answer offset 65+k (benchmark name)
assert copy_distance == 65
print(f"[task] episode={EP} tokens; validation 40x{EP}=5160 tokens, 40x{L}=2560 scored")
print(f"[task] benchmark copy distance (content k -> answer 65+k) = {copy_distance} steps")

# ------------------------- scored-position credit indexing (v1.1 correction)
# Losses (B.6)-(B.8) target x[t+1]; mask (B.5) scores episode offsets 65..128.
scored = list(range(65, 129))                # 64 scored positions per episode
write_of = {}
for o in scored:
    tgt_off = o + 1                          # target token sits at episode offset o+1
    if tgt_off <= 128:
        write_of[o] = tgt_off - 65           # answer token at tgt_off repeats content (tgt_off-65)
    else:
        write_of[o] = None                   # o = 128: next episode's first token; no same-episode write
assert set(write_of) == set(range(65, 129))
assert write_of[128] is None
for o in range(65, 128):
    assert write_of[o] == o - 64, (o, write_of[o])
    assert 1 <= write_of[o] <= 63            # content symbol 0 is never a scored target (delimited)
distances = {o - w for o, w in write_of.items() if w is not None}
assert distances == {64}, distances
credit_distance = 64
K_MIN = credit_distance + 1                  # inclusive chain must contain the write application
assert K_MIN == 65
print(f"[task] scored-position credit distance = {credit_distance} (target x[t+1] shift); "
      f"K_min = inclusive chain covering the write = {K_MIN}")

# ------------------------------------------- BPTT window coverage (corrected)
def empirical_coverage(Tw, episodes=2560):
    """Write-inside-window fraction over usable scored positions (pure index arithmetic)."""
    inside = total = 0
    for m in range(episodes):
        for o in scored:
            if write_of[o] is None:
                continue
            t = EP * m + o
            w = t - credit_distance          # stream position of the same-episode write
            total += 1
            s = Tw * (t // Tw)               # window containing t
            if s <= w <= s + Tw - 1:
                inside += 1
    return inside / total

for Tw in (128, 256):
    exact = (Tw - credit_distance) / Tw
    emp = empirical_coverage(Tw)
    assert abs(exact - {128: 0.5, 256: 0.75}[Tw]) < 1e-12, (Tw, exact)
    assert abs(emp - exact) < 1e-9, (Tw, emp, exact)
    print(f"[tbptt] T_w={Tw}: write-inside-window coverage = (T_w-64)/T_w = {exact:.4f} "
          f"(empirical over 2560 episodes: {emp:.6f})")
print("[tbptt] T_w=129 episode-aligned: every scored position has intra-window offset >= 65 > 64 "
      "-> coverage 1.0000 for same-episode writes (offset-128 target remains cross-episode)")

# ------------------------------- chain-length requirement assertions (real)
K_MAIN = 96    # recommended main comparison (D9)
K_DIAG = 32    # inherited-style diagnostic (O-11)
assert K_MAIN >= K_MIN, (K_MAIN, K_MIN)      # approved requirement: main K reaches the write cell
assert K_DIAG < K_MIN, (K_DIAG, K_MIN)       # documented structural limitation of the diagnostic
print(f"[egc] K_MAIN={K_MAIN} reaches the write cell with margin {K_MAIN-K_MIN}; "
      f"K_DIAG={K_DIAG} cannot reach it (margin {K_DIAG-K_MIN}) -- documented, testable hypothesis")

# ----------------------------------------------------- reference points / gates
p_u65 = 1 / 65
assert abs(p_u65 - 0.015385) < 1e-6
assert abs(3 * p_u65 - 0.046154) < 1e-6
assert abs(1 / 8 - 0.125) < 1e-12
assert abs(8 / 65 - 0.123077) < 1e-6
bands = [0.02, 3 * p_u65, 1 / 8, 0.5]
assert all(a < b for a, b in zip(bands, bands[1:])), bands   # Gate-1 bands ordered, disjoint, exhaustive
assert 3 * p_u65 < 1 / 8                                     # the 0.125 trap zone is non-empty
print(f"[refs] uniform-65 acc65 = {p_u65:.6f}; 3x-chance = {3*p_u65:.6f}; "
      f"constant-predictor = {1/8:.6f}; clear marker = 0.5")
print(f"[refs] trap zone [3x-chance, 1/8] = [{3*p_u65:.6f}, {1/8:.6f}] -- non-empty; "
      f"results there are NOT evidence of recall")
print(f"[refs] acc8 chance = {1/8:.6f}; pvalid uniform = {8/65:.6f}")

# ----------------------------- canonical operation accounting (E.3, OC-1..OC-11)
fwd_mm_L = lambda I: 3 * H * I + 3 * H * H          # 3 input gemv + 3 recurrent gemv
fwd_ewadd_L, fwd_ewmul_L, fwd_div_L, fwd_nonlin_L = 10 * H, 5 * H, 2 * H, 3 * H
bwd_mm_L = lambda I: 4 * H * H + 3 * H * I          # U_n^T x2, U_z^T, U_r^T + W_r^T, W_z^T, W_n^T
bwd_rank_L = lambda I: 3 * H * I + 3 * H * H        # outer products == their accumulations (OC-5)
bwd_ewmul_L, bwd_ewadd_L = 12 * H, 12 * H           # 11H adjoint products + 1H cache recompute (OC-4)

assert fwd_mm_L(I1) == 74_112 and fwd_mm_L(I2) == 98_304
assert bwd_mm_L(I1) == 90_496 and bwd_mm_L(I2) == 114_688
assert bwd_rank_L(I1) == 74_112 and bwd_rank_L(I2) == 98_304
assert (fwd_ewadd_L, fwd_ewmul_L, fwd_div_L, fwd_nonlin_L) == (1280, 640, 256, 384)
assert (bwd_ewmul_L, bwd_ewadd_L) == (1536, 1536)

head_mm = 3 * OUT * H + 2 * H * H                   # V1,V14,C + V2,V24 (fwd gemv == bwd adjoint)
head_rank = head_mm                                  # 5 outer products == 5 accumulations
head_bias = 3 * OUT + 2 * H                          # 451 bias elements
assert head_mm == 57_728 and head_bias == 451
# heads forward per position (OC-7)
hf_ewadd = head_bias + OUT + (2 * OUT + 2 * H)       # biases + softmax subtract-max + residuals
hf_ewmul = 2 + (2 * OUT + 2 * H) + 4 + 4             # CE negate+mask + squares + x1/2 + masks
hf_div, hf_nonlin, hf_reduce = OUT, OUT + 1, 2 + 4   # softmax div / exp+log / max,sum + 4 loss sums
assert (hf_ewadd, hf_ewmul, hf_div, hf_nonlin, hf_reduce) == (902, 396, 65, 66, 6)
# heads backward per position
hb_mm, hb_rank = head_mm, head_rank
hb_ewadd = OUT + (2 * OUT + 2 * H) + OUT + (2 * OUT + 2 * H) + 5 * H + H
hb_ewmul = 2 * OUT + 2 * H
assert (hb_ewadd, hb_ewmul) == (1670, 386)

tok_mm_fwd = fwd_mm_L(I1) + fwd_mm_L(I2) + head_mm
tok_mm_bwd = bwd_mm_L(I1) + bwd_mm_L(I2) + head_mm
tok_rank = bwd_rank_L(I1) + bwd_rank_L(I2) + head_rank
tok_ewadd = 2 * fwd_ewadd_L + hf_ewadd + 2 * bwd_ewadd_L + hb_ewadd
tok_ewmul = 2 * fwd_ewmul_L + hf_ewmul + 2 * bwd_ewmul_L + hb_ewmul
tok_div = 2 * fwd_div_L + hf_div
tok_nonlin = 2 * fwd_nonlin_L + hf_nonlin
tok_reduce = hf_reduce
assert tok_mm_fwd == 230_144 and tok_mm_bwd == 262_912 and tok_rank == 230_144
assert (tok_ewadd, tok_ewmul, tok_div, tok_nonlin, tok_reduce) == (8204, 5134, 577, 834, 6)
mac_equiv = tok_mm_fwd + tok_mm_bwd + tok_rank
assert mac_equiv == 723_200
print(f"[ops] per token: mm fwd={tok_mm_fwd} bwd={tok_mm_bwd}; rank1_mul={tok_rank}; "
      f"rank1_add={tok_rank}; MAC-equiv={mac_equiv}")
print(f"[ops] per token elementwise: ew_add={tok_ewadd} ew_mul={tok_ewmul} div={tok_div} "
      f"nonlinear={tok_nonlin} vec_reduce={tok_reduce}; vec_dot=0 (OC-11); control excluded (OC-10)")

tok = 120_000
tot = mac_equiv * tok
assert tot == 86_784_000_000
n_windows = -(-tok // 256)
assert n_windows == 469 and 468 * 256 == 119_808 and tok - 468 * 256 == 192
print(f"[ops] 120k-token BPTT run = {tot:.4e} MAC-equivalents (dense mm + rank1_mul)")
print(f"[ops]   rank1_add={tok_rank*tok:.4e}  ew_add={tok_ewadd*tok:.4e}  ew_mul={tok_ewmul*tok:.4e}  "
      f"div={tok_div*tok:.4e}  nonlinear={tok_nonlin*tok:.4e}  vec_reduce={tok_reduce*tok:.4e}")
adam_mul, adam_add, adam_div, adam_nl = 5 * n_total, 3 * n_total, n_total, n_total
assert (adam_mul, adam_add, adam_div, adam_nl) == (1_156_815, 694_089, 231_363, 231_363)
print(f"[ops] Adam per window (OC-8) x{n_windows}: ew_mul={adam_mul*n_windows:.4e} "
      f"ew_add={adam_add*n_windows:.4e} div={adam_div*n_windows:.4e} nonlinear={adam_nl*n_windows:.4e}")
print(f"[ops] grad-norm reporting per window (OC-9) x{n_windows}: ew_mul={n_total*n_windows:.4e} "
      f"vec_reduce={n_total*n_windows:.4e} nonlinear={28*n_windows:.4e}")
ext_cells = 4 * n_windows
ext_mac = ext_cells * fwd_mm_L(I1)
print(f"[ops] lookahead extension (D16): {ext_cells} layer-1-only forward cells = "
      f"{ext_mac:.4e} MAC-equiv ({ext_mac/tot*100:.3f}% of run total)")
evals = 8 * 5160 * tok_mm_fwd
print(f"[ops] 8 validation passes (forward mm only) = {evals:.4e} MAC-equivalents "
      f"(+ softmax/loss canonical ops per position, argmax reduce per position)")

# ------------------------------------------------------------ EGC structures
d_max, dA_max = 4, 16     # inherent target delays {1,4}; randomized deadline delay max
step_bytes = 4 * H * B + 2 + 5 * H * B   # L1: r,z,n,h_prev + token id; L2: r,z,n,h_prev,h_in
assert step_bytes == 9_218
for K in (K_MAIN, K_DIAG):
    D = K + d_max + dA_max + 8
    print(f"[egc] K={K}: ring depth D={D} slots, ring bytes={D*step_bytes} "
          f"({D*step_bytes/2**20:.3f} MiB)")

l1_chain = bwd_mm_L(I1) + bwd_rank_L(I1)          # 164,608 MAC-equiv per chain step (layer 1)
l2_chain = bwd_mm_L(I2) + bwd_rank_L(I2)          # 212,992 MAC-equiv per chain step (layer 2)
l1_head, l2_head = OUT * H, H * H                 # head adjoint matvec (== its rank1 pair)
l1_recompute = fwd_mm_L(I1)                        # span recompute per step, layer 1 only
l2_recompute = fwd_mm_L(I1) + fwd_mm_L(I2)         # span recompute per step, both layers
K = K_MAIN
vp_l1 = K * l1_chain + l1_head
vp_l2 = K * (l1_chain + l2_chain) + l2_head
a_l1 = vp_l1 + K * l1_recompute + l1_head
a_l2 = vp_l2 + K * l2_recompute + l2_head
assert (K * l1_chain, K * (l1_chain + l2_chain)) == (15_802_368, 36_249_600)
assert (K * l1_recompute, K * l2_recompute) == (7_114_752, 16_551_936)
print(f"[egc] per-event MAC-equiv at K={K}: VP L1={vp_l1:.4e} L2={vp_l2:.4e} CE={vp_l2 - l2_head + l1_head:.4e}; "
      f"A L1={a_l1:.4e} L2={a_l2:.4e} CE={a_l2 - 2*l2_head + 2*l1_head:.4e} (A adds the span recompute)")
adam_L1 = n_L1 + (OUT * H + OUT)
adam_L2 = n_L1 + n_L2 + (H * H + H)
adam_CE = n_L1 + n_L2 + (OUT * H + OUT)
assert (adam_L1, adam_L2, adam_CE) == (82_881, 189_696, 181_569)
print(f"[egc] sparse-Adam affected elements per applied event (D17): L1={adam_L1} L2={adam_L2} CE={adam_CE}")

ver_bytes = (3 * OUT * H + 11 * H * H) * B   # V1,V14,C + V2,V24 + U1x3,U2x3,W2x3
assert ver_bytes == 1_641_472, ver_bytes
print(f"[egc] VP version generation: 14 chain-read stores, {ver_bytes} B = {ver_bytes/2**20:.3f} MiB")
print(f"[egc] analytic live-version bound with 32 pending events: "
      f"{33*ver_bytes/2**20:.1f} MiB (worst case; expected far less; must be measured)")

evt_unique = 4 * H * B + 8
per_step = step_bytes + (3 * OUT + 2 * H) * B + 2 * H * B   # cell + head cache + V2/V24 targets
assert per_step == 14_874
Tw = 256
print(f"[mem] BPTT window T_w={Tw}: activation cache ~{per_step} B/step -> "
      f"{per_step*Tw/2**20:.2f} MiB")
print(f"[mem] per-event unique record <= ~{evt_unique} B; thresholds/histograms/stability < 10 KB (fixed arrays)")

print("ALL ASSERTIONS PASSED")
