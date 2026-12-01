#!/usr/bin/env python3
"""Stage 2.6 pre-implementation verification (spec v1.3.5, 2026-11-30).

Independent parameter-count and design-arithmetic checks for the REVISED
Stage 2.6 GRU specification. This script contains no learning code and is
not part of the experiment implementation. Every number quoted in
stage26_gru_spec.md (v1.3.1) is recomputed and asserted here so it can be
audited. The only operations performed are integer/float arithmetic on
declared constants; nothing is trained, generated, or measured.

v1.2 changes vs the v1.1 listing (the five follow-up review corrections):
  * VP live-version bound rebuilt from the three per-queue caps of 32 and
    the channel-specific pin subsets (L1 4 stores, L2 10, CE 10; no event
    pins all 14): cap-based per-queue bound 96,534,528 B = 92.0625 MiB
    (replaces v1.1's 51.7 MiB, which assumed one global 32-event pool in
    which every event pinned all 14 stores), plus the per-store worst-case
    table (sum of per-store maxima 102,858,752 B, loose by the 6,324,224 B
    token-head pair coupling) and the deadline-aware bound 76,595,200 B;
  * EGC per-event costs completed: head backward counts the head adjoint
    matvec AND the head-gradient outer product (v1.1 collapsed them into
    one matvec-sized term), and EGC-A counts the additional forward head
    computation (gemv + bias; CE adds the full softmax);
  * the 65 CE backward mask multiplications counted under
    compute-all-mask-after: backward head ew_mul 386 -> 451, per-token
    ew_mul 5,134 -> 5,199 (MAC-equivalent headline unchanged at 723,200);
  * Adam: exact declared equation (alpha_t form, elementwise equal to
    Kingma-Ba Algorithm 1) with recalculated per-element primitive counts
    6 ew_mul + 4 ew_add + 1 div + 1 nonlinear (v1.1 declared "5 ew_mul +
    3 ew_add", which both omitted the g^2 square in the v-update and
    contradicted its own decomposition, whose adds sum to 4); run-level
    optimizer totals recomputed accordingly;
  * gradient-norm reporting (OC-9): one vec_reduce per tensor = 28 per
    window (v1.1's run figure used one per parameter, contradicting its
    own convention);
  * EGC step-record schema: the five head outputs (3,608 B/step) are
    explicit fields; per-step record 9,218 -> 12,826 B; ring bytes
    updated accordingly (BPTT per-step total 14,874 B unchanged).

v1.3 changes vs the v1.2 listing (the EGC-VP exactness correction, spec
D.2a): the recorded-activation cache is NOT, under online parameter drift,
the evaluation of the declared span surrogate at a single parameter vector
(Proposition 1), so v1.2's unconditional fast-path claim is retracted.
  * VP pinning superseded by the emission snapshot: every event snapshots
    the COMPLETE 28-tensor vector at creation (1,850,904 B per distinct
    generation, COW-shared). Cap-based worst case 3 x 32 x 1,850,904 =
    177,686,784 B = 169.4553 MiB; the per-tensor accounting (96 distinct
    generations of each tensor) is IDENTICAL -- the v1.2 6,324,224 B
    token-head-pair slack is gone because every event pins every store;
    deadline-aware (32+32+16) x 1,850,904 = 148,072,320 B = 141.2128 MiB;
  * the ring slot carries an 8 B update-counter sidecar (the no-drift
    certificate): slot 12,826 -> 12,834 B; ring bytes 1,591,416 B (K=96)
    and 770,040 B (K=32); the shared step-record schema (12,826 B) and the
    BPTT per-step cache (14,874 B) are unchanged;
  * VP per-event totals are dual-valued: certified fast path (no drift)
    15,819,008 / 36,282,368 / 36,266,240; recompute under drift = the
    EGC-A totals 22,942,080 / 52,850,688 / 52,826,496 -- exactness is by
    construction (snapshot + span recompute), not by cache identity;
  * everything else (parameters, task math, coverage, operation
    accounting, Adam counts, head-cache schema) is unchanged from v1.2.

v1.3.1 changes vs the v1.3 listing (the final accuracy cleanup):
  * D.2 statements corrected (no arithmetic): the no-drift guarantee is
    one-directional (no update => recorded and recomputed values match;
    matching values under drift remain possible by coincidence, so no
    "iff" is claimed), and the G_VP - G_A difference (equation D.2 kept)
    can be zero even when the parameters changed -- a zero difference is
    never evidence of no drift (the counter certificate detects drift);
  * per-step processing order declared (spec D.10a: record -> apply due
    updates -> receive feedback and save the model); the sidecar is the
    counter at the record phase (before the step's own update phase) and
    the snapshot/creation counter is the post-update-phase value; new
    same-step coincidence test S6 (spec F.3). No arithmetic changes;
  * the layer-1 input adjoint is NOT computed (v1.3.1): the backward
    result for the original input x_tau is discarded because x is fixed
    data, so the three W^(1)T matvecs (3HI = 24,960 mm_mac) and the 2H
    input-adjoint sums (256 ew_add) are skipped per layer-1 backward
    step. Layer 2 is untouched (its W^(2)T matvecs are the required
    cross-layer path). Affected totals: layer-1 backward mm_mac
    90,496 -> 65,536 (4H^2) and ew_add 1,536 -> 1,280 (10H); per-token
    mm_mac 493,056 -> 468,096 and MAC-equivalents 723,200 -> 698,240;
    per-token ew_add 8,204 -> 7,948; 120k-run MAC-equivalents
    8.6784e10 -> 8.37888e10 and ew_add 9.8448e8 -> 9.5376e8; extension
    share 0.160% -> 0.166%; EGC chain steps: layer-1-only
    164,608 -> 139,648, both-layer 377,600 -> 352,640; VP certified
    fast-path per-event 15,819,008/36,282,368/36,266,240 ->
    13,422,848/33,886,208/33,870,080; recompute = A
    22,942,080/52,850,688/52,826,496 -> 20,545,920/50,454,528/50,430,336;
    VP ew_add per event 147,586/295,168/295,042 ->
    123,010/270,592/270,466; rank1_mul/rank1_add/ew_mul/div/nonlinear/
    vec_reduce, Adam, memory bounds and all v1.3 structures unchanged.

v1.3.5 changes vs the v1.3.4 listing (the adjoint-recursion correction):
  * (C.5) corrected: the n-path carry adjoint is r*(U_n^T*gbn) -- diag(r)
    acts AFTER U_n^T (the transpose of (C.1)'s n-path term); v1.3.4's
    printed U_n^T(r*gbn) applied diag(r) on the wrong side and is wrong
    whenever U_n has off-diagonal mass. Found by the BPTT-first
    implementation work unit's finite-difference checks (2026-11-30).
  * The corrected form shares ONE U_n^T matvec per layer step between
    (C.4) and the carry term: layer-1 backward mm_mac 65,536 (4H^2) ->
    49,152 (3H^2); layer 2 114,688 -> 98,304; per-token mm_mac
    468,096 -> 435,328 and MAC-equivalents 698,240 -> 665,472;
    120k-run MAC-equivalents 8.37888e10 -> 7.98566e10; extension share
    0.166% -> 0.174%; EGC chain steps: layer-1-only 139,648 -> 123,264,
    both-layer 352,640 -> 319,872; VP certified fast path
    13,422,848/33,886,208/33,870,080 -> 11,849,984/30,740,480/30,724,352;
    recompute = A 20,545,920/50,454,528/50,430,336 ->
    18,973,056/47,308,800/47,284,608. All elementwise counts, rank1
    counts, Adam, memory bounds, the parameter count and all v1.3/v1.3.1
    structures unchanged.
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
# v1.3.1: the layer-1 input adjoint (gradient w.r.t. the data x_tau) is NOT
# computed -- x is fixed stream data and a leaf of every declared objective,
# so the gradient has no consumer (spec C.4/D.3/D.6). The three W^(1)T
# matvecs (3HI) and the 2H input-adjoint pairwise sums are skipped.
# v1.3.5: the corrected (C.5) n-path carry adjoint r*(U_n^T*gbn) shares the
# single U_n^T matvec with (C.4)'s gbr, so the per-layer-step backward mm
# count is 3H^2 (was 4H^2 = two U_n^T products at v1.3.1-v1.3.4). Layer 2
# keeps its three W^(2)T matvecs -- the cross-layer path (C.6) that seeds
# g^(1)_tau and must not be removed.
bwd_mm_L1 = 3 * H * H                       # U_n^T x1 (shared C.4/C.5), U_z^T, U_r^T (no W^(1)T)
bwd_mm_L = lambda I: 3 * H * H + 3 * H * I  # layer 2: + W_r^T, W_z^T, W_n^T (cross-layer seed)
bwd_rank_L = lambda I: 3 * H * I + 3 * H * H        # outer products == their accumulations (OC-5)
bwd_ewmul_L = 12 * H                        # 11H adjoint products + 1H cache recompute (OC-4)
bwd_ewadd_L1 = 10 * H                       # v1.3.1: no input-adjoint sum (was 12H incl. 2H)
bwd_ewadd_L2 = 12 * H                       # unchanged: input-adjoint sum 2H is required here

assert fwd_mm_L(I1) == 74_112 and fwd_mm_L(I2) == 98_304
assert bwd_mm_L1 == 49_152 and bwd_mm_L(I2) == 98_304
assert bwd_rank_L(I1) == 74_112 and bwd_rank_L(I2) == 98_304
assert (fwd_ewadd_L, fwd_ewmul_L, fwd_div_L, fwd_nonlin_L) == (1280, 640, 256, 384)
assert (bwd_ewmul_L, bwd_ewadd_L1, bwd_ewadd_L2) == (1536, 1280, 1536)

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
# v1.2 correction 3: the CE backward seed delta = m*(q - onehot) carries the same
# mask multiply as the regression seeds m*rho (compute-all-mask-after, OC-7).
# v1.1 counted only the 386 regression mask scalings; the 65 CE mask
# multiplications are added here (backward head ew_mul 386 -> 451).
hb_ewmul = 2 * OUT + 2 * H + OUT                     # m*rho scalings 386 + CE delta mask 65
assert (hb_ewadd, hb_ewmul) == (1670, 451)
assert hb_ewadd == 65 + 386 + 451 + 640 + 128        # delta; residual recompute; bias accumulations;
                                                     # five 128-wide adjoint seeds; cross-layer seed

tok_mm_fwd = fwd_mm_L(I1) + fwd_mm_L(I2) + head_mm
tok_mm_bwd = bwd_mm_L1 + bwd_mm_L(I2) + head_mm
tok_rank = bwd_rank_L(I1) + bwd_rank_L(I2) + head_rank
tok_ewadd = 2 * fwd_ewadd_L + hf_ewadd + bwd_ewadd_L1 + bwd_ewadd_L2 + hb_ewadd
tok_ewmul = 2 * fwd_ewmul_L + hf_ewmul + 2 * bwd_ewmul_L + hb_ewmul
tok_div = 2 * fwd_div_L + hf_div
tok_nonlin = 2 * fwd_nonlin_L + hf_nonlin
tok_reduce = hf_reduce
assert tok_mm_fwd == 230_144 and tok_mm_bwd == 205_184 and tok_rank == 230_144
assert (tok_ewadd, tok_ewmul, tok_div, tok_nonlin, tok_reduce) == (7948, 5199, 577, 834, 6)
mac_equiv = tok_mm_fwd + tok_mm_bwd + tok_rank
assert mac_equiv == 665_472
print(f"[ops] per token: mm fwd={tok_mm_fwd} bwd={tok_mm_bwd}; rank1_mul={tok_rank}; "
      f"rank1_add={tok_rank}; MAC-equiv={mac_equiv}")
print(f"[ops]   layer-1 backward skips the input adjoint (v1.3.1) and shares one U_n^T "
      f"between (C.4) and the (C.5) carry term (v1.3.5): mm {bwd_mm_L1} (3H^2, was "
      f"{4*H*H} at v1.3.1-v1.3.4 and {4*H*H + 3*H*I1} at v1.1-v1.3), ew_add {bwd_ewadd_L1} "
      f"(10H, was {12*H}); layer-2 backward {bwd_mm_L(I2)} incl. the required W^(2)T "
      f"cross-layer matvecs (was {4*H*H + 3*H*I2})")
print(f"[ops] per token elementwise: ew_add={tok_ewadd} ew_mul={tok_ewmul} div={tok_div} "
      f"nonlinear={tok_nonlin} vec_reduce={tok_reduce}; vec_dot=0 (OC-11); control excluded (OC-10)")

tok = 120_000
tot = mac_equiv * tok
assert tot == 79_856_640_000
n_windows = -(-tok // 256)
assert n_windows == 469 and 468 * 256 == 119_808 and tok - 468 * 256 == 192
print(f"[ops] 120k-token BPTT run = {tot:.4e} MAC-equivalents (dense mm + rank1_mul; "
      f"was 8.37888e+10 at v1.3.1-v1.3.4 and 8.6784e+10 before the v1.3.1 skip)")
print(f"[ops]   rank1_add={tok_rank*tok:.4e}  ew_add={tok_ewadd*tok:.4e}  ew_mul={tok_ewmul*tok:.4e}  "
      f"div={tok_div*tok:.4e}  nonlinear={tok_nonlin*tok:.4e}  vec_reduce={tok_reduce*tok:.4e}")

# Adam (OC-8, v1.2; D18): exact declared equation, alpha_t form, elementwise
# equal to Kingma-Ba Algorithm 1 (m_hat = m/(1-b1^t), v_hat = v/(1-b2^t),
# theta -= eta * m_hat/(sqrt(v_hat)+eps) algebraically collapses to the form
# below with alpha_t = eta*sqrt(1-b2^t)/(1-b1^t) and eps_hat = eps*sqrt(1-b2^t)).
#   m <- b1*m + (1-b1)*g      : 2 ew_mul + 1 ew_add
#   v <- b2*v + (1-b2)*g^2    : 3 ew_mul + 1 ew_add   (the g^2 square IS counted;
#                               v1.1's 2-mul v-update omitted it)
#   sqrt(v) 1 nonlinear; +eps_hat 1 ew_add; m/(...) 1 div; *alpha_t 1 ew_mul;
#   theta -= (.) 1 ew_add;  alpha_t / eps_hat are per-step scalars (control).
# Per-element totals: 6 ew_mul + 4 ew_add + 1 div + 1 nonlinear.
# (v1.1 declared "5 ew_mul + 3 ew_add": its own decomposition sums to 4 adds,
# and its 2-mul v-update omitted the g^2 square; both corrected here.)
adam_m_mul, adam_m_add = 2, 1
adam_v_mul, adam_v_add = 3, 1            # v1.2: g^2 square counted (was 2 ew_mul in v1.1)
adam_fin_mul, adam_fin_add, adam_fin_div, adam_fin_nl = 1, 2, 1, 1
adam_per_elem = (adam_m_mul + adam_v_mul + adam_fin_mul,
                 adam_m_add + adam_v_add + adam_fin_add,
                 adam_fin_div, adam_fin_nl)
assert adam_per_elem == (6, 4, 1, 1), adam_per_elem
adam_mul, adam_add, adam_div, adam_nl = 6 * n_total, 4 * n_total, n_total, n_total
assert (adam_mul, adam_add, adam_div, adam_nl) == (1_388_178, 925_452, 231_363, 231_363)
print(f"[ops] Adam per element (OC-8, D18): m 2mul+1add; v 3mul+1add (g^2 counted); "
      f"finalize 1mul+2add+1div+1nonlinear -> {adam_per_elem} (v1.1's 5mul+3add was "
      f"self-contradictory and omitted the square)")
print(f"[ops] Adam per window (OC-8) x{n_windows}: ew_mul={adam_mul*n_windows:.4e} "
      f"ew_add={adam_add*n_windows:.4e} div={adam_div*n_windows:.4e} nonlinear={adam_nl*n_windows:.4e}")
# grad-norm reporting (OC-9, v1.2): one reduction PER TENSOR, 28 per window
# (v1.1's run-level vec_reduce figure used one per parameter, contradicting OC-9)
assert 28 * n_windows == 13_132
print(f"[ops] grad-norm reporting per window (OC-9) x{n_windows}: ew_mul={n_total*n_windows:.4e} "
      f"vec_reduce={28*n_windows} (one per tensor, 28/window) nonlinear={28*n_windows:.4e}")
ext_cells = 4 * n_windows
ext_mac = ext_cells * fwd_mm_L(I1)
print(f"[ops] lookahead extension (D16): {ext_cells} layer-1-only forward cells = "
      f"{ext_mac:.4e} MAC-equiv ({ext_mac/tot*100:.3f}% of run total)")
evals = 8 * 5160 * tok_mm_fwd
print(f"[ops] 8 validation passes (forward mm only) = {evals:.4e} MAC-equivalents "
      f"(+ softmax/loss canonical ops per position, argmax reduce per position)")

# ------------------------------------------------------------ EGC structures
d_max, dA_max = 4, 16     # inherent target delays {1,4}; randomized deadline delay max
cell_bytes = 4 * H * B + 2 + 5 * H * B   # L1: r,z,n,h_prev + token id; L2: r,z,n,h_prev,h_in
assert cell_bytes == 9_218
head_cache = (3 * OUT + 2 * H) * B       # p1,p14,q (65 each) + p2,p24 (128 each), float64
assert head_cache == 3_608
# v1.2 correction 5: the five head outputs are explicit per-step-record fields
step_record = cell_bytes + head_cache
assert step_record == 12_826
# v1.3: each ring slot additionally carries the 8 B update-counter sidecar of
# the no-drift certificate (spec D.2a/D.5); the shared step-record schema and
# the BPTT per-step cache are unchanged. v1.3.1 (D.10a): the sidecar is the
# counter at the RECORD phase of the processing step -- before that step's own
# update phase; an event's creation counter is the post-update-phase value of
# its t_err step; the certificate therefore covers "no applied update in the
# update phases of steps t-K+1 .. t_err" exactly (counter arithmetic).
sidecar_bytes = 8
ring_slot = step_record + sidecar_bytes
assert ring_slot == 12_834
for K in (K_MAIN, K_DIAG):
    D = K + d_max + dA_max + 8
    print(f"[egc] K={K}: ring depth D={D} slots, slot={ring_slot} B "
          f"(record {step_record} + sidecar {sidecar_bytes}), ring bytes={D*ring_slot} "
          f"({D*ring_slot/2**20:.3f} MiB); shared record schema unchanged at {step_record} B")
tgt2_bytes = 2 * H * B                    # detached V2/V24 targets (BPTT window cache only)
per_step = step_record + tgt2_bytes
assert per_step == 14_874
print(f"[mem] BPTT per-step cache = step record {step_record} + V2/V24 detached targets "
      f"{tgt2_bytes} = {per_step} B (total unchanged; decomposition restated)")
Tw = 256
print(f"[mem] BPTT window T_w={Tw}: activation cache ~{per_step} B/step -> "
      f"{per_step*Tw/2**20:.2f} MiB")

# --------------- VP emission-snapshot bound (v1.3; spec D.2a / E.2a)
# v1.3 design: every event snapshots the COMPLETE 28-tensor vector at creation
# (t_err); snapshots are COW-shared across events created without an
# intervening update. The v1.2 per-event pin subsets (4/10/10 stores) and the
# resulting 92.06 MiB live-version bound are superseded. The 14 chain-read
# stores of spec D.6 remain the set the chain backward READS; their combined
# size is kept as a structural constant of that table.
b_token_head = OUT * H * B               # (65,128) matrix, float64
b_square_head = H * H * B                # (128,128) matrix, float64
ver_bytes = 3 * b_token_head + 11 * b_square_head   # V1,V14,C + V2,V24 + U1x3,U2x3,W2x3
assert ver_bytes == 1_641_472, ver_bytes
snapshot_bytes = n_total * B             # all 28 tensors, float64
assert snapshot_bytes == 1_850_904
QCAP = 32                                 # per-queue pending cap (D10): three queues
bound_l1 = QCAP * snapshot_bytes
bound_l2 = QCAP * snapshot_bytes
bound_ce = QCAP * snapshot_bytes
bound_total = bound_l1 + bound_l2 + bound_ce
assert (bound_l1, bound_l2, bound_ce) == (59_228_928, 59_228_928, 59_228_928)
assert bound_total == 177_686_784 and abs(bound_total / 2**20 - 169.455322265625) < 1e-9
# Per-tensor view: every event pins every store, so each of the 28 tensors has
# at most 96 distinct retained generations and the per-tensor sum equals the
# per-queue total EXACTLY (the v1.2 6,324,224 B token-head-pair coupling slack
# is gone: with full-vector snapshots there are no per-event subset differences).
gen_per_tensor = 3 * QCAP                 # 96 = 32 + 32 + 32
per_tensor_sum = gen_per_tensor * snapshot_bytes
assert per_tensor_sum == bound_total
slack = per_tensor_sum - bound_total
assert slack == 0
# Deadline-aware bound (holds only under the declared-default timing, D10):
# at most one emission per channel per step and Delta <= 16 pending steps give
# CE queue <= 16 pending (one channel feeds it); L1/L2 can reach their caps.
bound_deadline = (QCAP + QCAP + 16) * snapshot_bytes
assert bound_deadline == 148_072_320 and abs(bound_deadline / 2**20 - 141.2127685546875) < 1e-9
print(f"[egc] VP emission snapshot (v1.3): full 28-tensor vector = {snapshot_bytes} B "
      f"= {snapshot_bytes/2**20:.4f} MiB per distinct generation (COW-shared; "
      f"14 chain-read stores of D.6 total {ver_bytes} B = {ver_bytes/2**20:.3f} MiB)")
print(f"[egc] VP snapshot cap-based bound (caps 32/32/32): L1={bound_l1} L2={bound_l2} "
      f"CE={bound_ce} -> total {bound_total} B = {bound_total/2**20:.4f} MiB "
      f"(supersedes the v1.2 14-store live-version bound of 96,534,528 B; "
      f"live params already counted in E.1)")
print(f"[egc] per-tensor accounting: 96 distinct generations x {snapshot_bytes} B = "
      f"{per_tensor_sum} B -- IDENTICAL to the per-queue total (slack {slack}; the v1.2 "
      f"6,324,224 B pair-coupling slack is gone: every event pins all 28 stores)")
print(f"[egc] deadline-aware bound (Delta<=16, CE queue <= 16 pending): "
      f"{bound_deadline} B = {bound_deadline/2**20:.4f} MiB; the cap-based bound stays "
      f"the declared one (deadline distribution is an unresolved default, O-1)")
# No-drift certificate arithmetic (spec D.2a + D.10a): the certificate passes iff the
# per-slot update-counter sidecar is constant over slots t-K+1..t AND equal to
# the creation counter; the counter is non-decreasing, so endpoint equality is
# equivalent to all-equality, and any applied update in the update phases of
# steps t-K+1 through t_err (inclusive of t_err itself -- the update phase
# precedes feedback within a step, D.10a) necessarily increments a compared
# value. Both drift locations the review names (inside the span; between
# prediction t and error availability t_err) are detected, as is an update due
# exactly when feedback arrives (S6, spec F.3). A failed certificate forces the
# canonical span recompute and is counted; a passed one permits the fast path,
# bit-identical to the recompute (Proposition 2). This equivalence is exact in
# the COUNTER domain; matching SCORES under drift remain possible by
# coincidence (spec D.2) and are never used as a drift gate.

# ------------------------------- EGC per-event costs (v1.2; correction 2)
# v1.3.1: chain steps inherit the layer-1 backward correction (no input adjoint).
l1_chain = bwd_mm_L1 + bwd_rank_L(I1)             # 123,264 MAC-equiv per layer-1 chain step (v1.3.5)
l2_chain = bwd_mm_L(I2) + bwd_rank_L(I2)          # 196,608 MAC-equiv per layer-2 chain step
assert (l1_chain, l2_chain) == (123_264, 196_608)
assert bwd_mm_L1 + bwd_mm_L(I2) == 147_456                        # per-category detail
assert bwd_rank_L(I1) + bwd_rank_L(I2) == 172_416                  # rank1_mul == rank1_add
# Head backward per event: adjoint matvec AND head-gradient outer product
# (v1.1 collapsed the pair into one matvec-sized term).
head_bwd_tok = 2 * OUT * H         # token head: matvec 8,320 + outer product 8,320
head_bwd_h = 2 * H * H             # 128-wide head: matvec 16,384 + outer product 16,384
assert (head_bwd_tok, head_bwd_h) == (16_640, 32_768)
# Mask convention inside event chains: events exist only at m_t = 1 positions
# (D7), so no separate backward mask multiply is counted; the seed residual is
# computed once per event (cache read for VP, span recompute for A).
l1_recompute = fwd_mm_L(I1)                        # span recompute per step, layer 1 only
l2_recompute = fwd_mm_L(I1) + fwd_mm_L(I2)         # span recompute per step, both layers
K = K_MAIN
vp_l1 = K * l1_chain + head_bwd_tok
vp_l2 = K * (l1_chain + l2_chain) + head_bwd_h
vp_ce = K * (l1_chain + l2_chain) + head_bwd_tok
a_l1 = vp_l1 + K * l1_recompute + OUT * H          # + forward head gemv (A only)
a_l2 = vp_l2 + K * l2_recompute + H * H
a_ce = vp_ce + K * l2_recompute + OUT * H
assert (K * l1_chain, K * (l1_chain + l2_chain)) == (11_833_344, 30_707_712)
assert (K * l1_recompute, K * l2_recompute) == (7_114_752, 16_551_936)
assert (vp_l1, vp_l2, vp_ce) == (11_849_984, 30_740_480, 30_724_352)
assert (a_l1, a_l2, a_ce) == (18_973_056, 47_308_800, 47_284_608)
print(f"[egc] per-event MAC-equiv at K={K}: VP certified fast path L1={vp_l1} L2={vp_l2} "
      f"CE={vp_ce}; VP recompute under drift = A: L1={a_l1} L2={a_l2} CE={a_ce} "
      f"(exactness is by construction -- snapshot + span recompute -- not by cache "
      f"identity; spec D.2a; chain steps exclude the never-consumed layer-1 input "
      f"adjoint, v1.3.1; one shared U_n^T per layer step, v1.3.5)")
print(f"[egc]   chain step MAC-equiv: layer-1-only {l1_chain} (mm {bwd_mm_L1} + rank1 "
      f"{bwd_rank_L(I1)}, was 139,648 at v1.3.1-v1.3.4 and 164,608 before the v1.3.1 "
      f"skip); both-layer {l1_chain + l2_chain} (mm {bwd_mm_L1 + bwd_mm_L(I2)} + rank1 "
      f"{bwd_rank_L(I1) + bwd_rank_L(I2)}, was 352,640 at v1.3.1-v1.3.4 and 377,600)")
print(f"[egc]   head backward per event: token head {head_bwd_tok} "
      f"(adjoint matvec {OUT*H} + outer product {OUT*H}); 128-wide head {head_bwd_h} "
      f"({H*H} + {H*H}); A forward head adds gemv {OUT*H} (token) / {H*H} (128-wide)")
# Elementwise per-event totals (chain + head components; MAC-equiv excludes them)
ew_chain_l1 = K * bwd_ewmul_L                      # ew_mul per layer-1 chain step (unchanged)
ew_chain_l2 = K * 2 * bwd_ewmul_L
ewadd_chain_l1 = K * bwd_ewadd_L1                  # v1.3.1: 10H per layer-1 chain step
ewadd_chain_l2 = K * (bwd_ewadd_L1 + bwd_ewadd_L2)
rankadd_chain_l1 = K * bwd_rank_L(I1)
rankadd_chain_l2 = K * (bwd_rank_L(I1) + bwd_rank_L(I2))
vp_ewadd = (ewadd_chain_l1 + 130, ewadd_chain_l2 + 256, ewadd_chain_l2 + 130)
vp_rankadd = (rankadd_chain_l1 + OUT * H, rankadd_chain_l2 + H * H,
              rankadd_chain_l2 + OUT * H)      # CE accumulates the 65x128 C gradient
assert vp_ewadd == (123_010, 270_592, 270_466), vp_ewadd
assert vp_rankadd == (7_123_072, 16_568_320, 16_560_256), vp_rankadd
print(f"[egc]   VP elementwise per event, certified fast path (ew_add / rank1_add): L1 {vp_ewadd[0]} / "
      f"{vp_rankadd[0]}; L2 {vp_ewadd[1]} / {vp_rankadd[1]}; CE {vp_ewadd[2]} / {vp_rankadd[2]} "
      f"(ew_mul = chain only: {ew_chain_l1} L1, {ew_chain_l2} L2/CE; ew_add reduced by the "
      f"v1.3.1 input-adjoint skip: was 147,586/295,168/295,042); A adds the span-recompute "
      f"elementwise ops (per cell L1 1280/640/256/384 ew_add/ew_mul/div/nonlinear; both layers "
      f"double them) and the forward-head ops (bias ew_add; CE softmax 65 ew_add + 65 nonlinear "
      f"+ 65 div + 2 vec_reduce)")
adam_L1 = n_L1 + (OUT * H + OUT)
adam_L2 = n_L1 + n_L2 + (H * H + H)
adam_CE = n_L1 + n_L2 + (OUT * H + OUT)
assert (adam_L1, adam_L2, adam_CE) == (82_881, 189_696, 181_569)
print(f"[egc] sparse-Adam affected elements per applied event (D17, OC-8 rates "
      f"6mul+4add+1div+1nonlinear per element): L1={adam_L1} L2={adam_L2} CE={adam_CE}")

evt_unique = 4 * H * B + 8
print(f"[mem] per-event unique record <= ~{evt_unique} B (+ one full {ring_slot} B slot copy "
      f"only if copy-on-evict ever fires; expected zero); thresholds/histograms/stability < 10 KB (fixed arrays)")

print("ALL ASSERTIONS PASSED")
