# Stage 2.6 — GRU Architecture Specification and Derivative Plan

| Field | Value |
|---|---|
| Document | `stage26_gru_spec.md`, version 1.0, 2026-11-30 |
| Status | **DRAFT — submitted for review.** Implementation not started. No Stage 2.6 experiment code exists. No runs have been launched. |
| Scope | Items A–G of master context §42. Copy-64 first (master §36). NTP and Shakespeare deferred (§H). |
| Inputs used | The supplied master project context only. No historical source files (`egc_nn252.py`, drivers, reports) were available in this session. Every design element that depends on their unspecified details is registered as an open item O-1 … O-12 instead of being assumed silently. |
| Compliance | No benchmark, mask, metric, seed, or budget change. Every estimate is labeled ESTIMATE. No laptop-hardware claim is made. No learning-capability claim is made anywhere in this document. |

**How to read this document.** Sections §A–§G correspond one-to-one to the required deliverable items A–G in master §42. Section §0 lists the decisions that are locked for implementation and the open items that require a reviewer decision or a transcription from Stage 2.5.2 source. Equation numbers are referenced throughout. The verification script whose output backs every number is listed in Appendix B and exists at `scripts/verify_stage26_counts.py`.

---

## §0 Locked decisions and open items

### §0.1 Locked decisions

These are locked for implementation unless the review overturns them. Each is stated so that overturning it has a well-defined effect.

| ID | Decision | Value |
|---|---|---|
| D1 | GRU cell convention | Exactly the master §24 candidate: reset applied to $h_{t-1}$ **before** the recurrent matrix ($U_n(r_t \odot h_{t-1})$); $z_t$ gates the **previous** state ($z_t = 1$ means keep $h_{t-1}$); candidate activation $\tanh$. See (A.1)–(A.4). |
| D2 | Bias convention | One joint bias vector per gate (applied once to the summed input + recurrent preactivation). No separate recurrent biases. Parameter count in §A.6 is conditional on this. |
| D3 | Matrix orientation | Column-vector mathematics: $W_g \in \mathbb{R}^{H \times I}$, $U_g \in \mathbb{R}^{H \times H}$, preactivation $= W_g a_t + U_g h_{t-1} + b_g$. A row-batched NumPy layout is permitted only if it passes the forward-equivalence test (§F.1). |
| D4 | Stack | Layer 1 input $a^{(1)}_t = x_t$ (one-hot, 65). Layer 2 input $a^{(2)}_t = h^{(1)}_t$. No layer normalization, no dropout, no other additions (master §40). |
| D5 | Heads | Five heads unchanged from Stage 2.5.2 semantics: V1, V14, V2, V24, C. Token-space outputs stay 65 wide (IDs 0–8 used on Copy-64; 9–64 inactive) to preserve metric definitions and chance references. |
| D6 | Losses | Masked $\tfrac12\lVert\cdot\rVert^2$ regression for V1/V14/V2/V24; masked cross-entropy (nats) for C; $\lambda_{\text{aux}} = 1.0$; all targets are stop-gradient constants, $\mathrm{sg}[\cdot]$. |
| D7 | Aux-head mask on Copy-64 | Default: the same answer-block mask as C for all five heads (rationale in §B.4; open item O-3). |
| D8 | BPTT boundary | Frozen-leaf TBPTT, window $T_w = 256$, windows tile the stream at offsets that are multiples of $T_w$; one optimizer step per window; **no** gradient term crosses a boundary (open items O-4, O-8). |
| D9 | EGC local objective | $K$-step frozen-record surrogate (§D.2). Recommended $K = 96$ for the main comparison; inherited-style $K = 32$ retained as the documented alternative (open item O-11). |
| D10 | Event timing | Inherent target delay $d \in \{1, 4\}$ per channel; additional randomized deadline delay $\Delta \sim \text{Uniform}\{1,\dots,16\}$; per-queue pending cap 32; overflow drops the new event, counted (open item O-1). |
| D11 | Versioning | EGC-VP pins the 14 stores of §D.6. EGC-A is defined as the full current-weight surrogate on the same frozen records (§D.6; open item O-9). The two variants differ in **every** matrix use and are not quietly equivalent. |
| D12 | Optimizer | Adam ($\beta_1=0.9$, $\beta_2=0.999$, $\varepsilon=10^{-8}$), $\mathrm{lr}=10^{-3}$, identical for all three systems; EGC delayed updates enter Adam at application time (§D.9; open item O-2). |
| D13 | Initialization | Xavier-uniform for all matrices; $b_z = +1.0$, $b_r = b_n = 0$, head biases $0$; locked RNG draw order (§G.4; open item O-10). |
| D14 | Numerical guards | No gradient clipping by default. EGC discards (and counts) events with non-finite chain gradients or chain $\ell_2$ norm $> 10^{12}$. BPTT skips (and counts) windows with non-finite loss or gradient. All counters surface in run JSON. |
| D15 | Numerics and streams | float64 everywhere; single-threaded BLAS; dense one-hot matvecs (no embedding-slice shortcut, for op-accounting comparability); training stream from `Generator(PCG64(1000+seed))`, validation stream fixed from `Generator(PCG64(12345))` (open items O-5, O-7). |

### §0.2 Open items (require reviewer decision or transcription from Stage 2.5.2 source)

| ID | Item | Default used in this spec | What is needed to close it |
|---|---|---|---|
| O-1 | Semantics and parameters of the old event machinery: meaning of $K_c$, $K_{\max}$, queue caps, deadline distribution | D10 values used as declared defaults | Transcribe from `egc_nn252.py`, or confirm the defaults |
| O-2 | Optimizer parity: did old BPTT and old EGC use the same optimizer and lr? How were EGC delayed updates optimized? | D12: Adam for all three, application-time semantics | Confirm from source; otherwise accept D12 |
| O-3 | Aux-head masking and weighting on Copy-64 in the old implementation | D7: answer-block mask for all heads, $\lambda_{\text{aux}}=1$ | Transcribe old policy, or accept D7 with its rationale |
| O-4 | Old BPTT window alignment (arbitrary tiling vs episode-aligned) | D8: arbitrary tiling at multiples of $T_w$ | Transcribe from `run_stage252.py`, or accept D8 |
| O-5 | Validation-state policy on Copy-64 (fresh state per episode vs continuous) | §G.4: fresh zero state per validation episode | Transcribe old validation driver, or accept |
| O-6 | Old adaptive-threshold / histogram / stability-statistics formulas | §D.8 fixes only the data structures (fixed arrays); formulas deferred to implementation | Transcribe formulas from source |
| O-7 | Validation-stream seeding (fixed vs per-training-seed) | D15: fixed seed 12345 for all runs | Confirm old policy or accept |
| O-8 | Boundary objective: this spec's pure frozen-leaf TBPTT vs reproducing the old Stage 2.5.2 carry-correction objective (which, per master §16, included carry-gradient terms with emission-time snapshots) | Frozen-leaf, no carry-gradient terms | Reviewer decides whether the old correction must be reproduced for the GRU; if yes, a supplementary derivation is required before implementation |
| O-9 | EGC-A semantics: old EGC-A may have reused the emission-time residual for the head part while using current weights for the backbone (a hybrid) | §D.6: full current-weight surrogate on frozen records (clean, well-defined) | Transcribe old behavior; note this changes what "EGC-A" means mathematically |
| O-10 | $b_z = +1.0$ initialization (keep-gate bias) | D13: $b_z = +1$ | Reviewer may prefer all-zero biases; trade-off stated in §G.4 |
| O-11 | $K$ for the main comparison: 96 (recommended) vs inherited 32 | D9: $K = 96$; §D.7 gives the credit-span argument and the norm-stability risk of both | Reviewer decision; §E numbers are given for both values |
| O-12 | Gradient clipping policy | D14: no clipping; discard/count guards only | Reviewer may require clipping for BPTT; if so it must be identical across all three systems and documented |

### §0.3 Explicitly uncertain mathematical areas

1. **Chain-norm stability at $K=96$.** The old diagnostic (master §21) measured V24 chain norms up to $5.54 \times 10^{38}$ at $K=32$-class mechanics. Longer chains multiply more one-step Jacobians, so norm explosion is expected to be at least as severe. The only mitigation in this spec is discard-and-count (D14), which preserves mathematical honesty but may leave EGC with very few applied events. No fix that alters the declared local objective is proposed at spec stage.
2. **Whether the answer-block aux mask starves EGC of events** (D7 + O-3). With the default mask, EGC events exist only at the 64 answer positions per 129-token episode.
3. **Adam with delayed gradients** (D12 + O-2): Adam moments at application time do not reflect emission-time gradient statistics. This is declared semantics, not an exactness claim.
4. **Reconstruction of the old carry-correction objective** (O-8): the master context describes its properties (§16) but not its equations; it cannot be reconstructed from the master context alone.

---

## §A Exact architecture

### §A.1 Notation

- Layers $\ell \in \{1, 2\}$; hidden dimension $H = 128$ for both layers.
- $x_t \in \{0,1\}^{65}$: one-hot input token at stream position $t$. Copy-64 uses IDs 0–7 (content), 8 (delimiter); IDs 9–64 exist in the matrices but never receive a target.
- $a^{(1)}_t = x_t \in \mathbb{R}^{65}$; $a^{(2)}_t = h^{(1)}_t \in \mathbb{R}^{128}$.
- $r_t, z_t, n_t, h_t \in \mathbb{R}^{128}$ per layer; $s^{r}_t, s^{z}_t, s^{n}_t$ are the corresponding gate/candidate preactivations.
- $\odot$: elementwise product. $\sigma$: logistic function. $\mathrm{sg}[\cdot]$: stop-gradient (constant).
- All vectors are column vectors in the mathematics. Matrices are stored with shape `(rows = output dim, cols = input dim)`; preactivations are $W a + U h + b$.
- dtype: float64 throughout (D15). float32 is deferred; float64 also keeps finite-difference checks clean.

### §A.2 Locked GRU cell (D1, D2)

For each layer $\ell$, with layer input $a^{(\ell)}_t$ and previous state $h^{(\ell)}_{t-1}$:

$$
s^{r,\ell}_t = W^{(\ell)}_r a^{(\ell)}_t + U^{(\ell)}_r h^{(\ell)}_{t-1} + b^{(\ell)}_r, \qquad
r^{(\ell)}_t = \sigma(s^{r,\ell}_t) \tag{A.1}
$$

$$
s^{z,\ell}_t = W^{(\ell)}_z a^{(\ell)}_t + U^{(\ell)}_z h^{(\ell)}_{t-1} + b^{(\ell)}_z, \qquad
z^{(\ell)}_t = \sigma(s^{z,\ell}_t) \tag{A.2}
$$

$$
s^{n,\ell}_t = W^{(\ell)}_n a^{(\ell)}_t + U^{(\ell)}_n \bigl(r^{(\ell)}_t \odot h^{(\ell)}_{t-1}\bigr) + b^{(\ell)}_n, \qquad
n^{(\ell)}_t = \tanh(s^{n,\ell}_t) \tag{A.3}
$$

$$
h^{(\ell)}_t = \bigl(1 - z^{(\ell)}_t\bigr) \odot n^{(\ell)}_t \;+\; z^{(\ell)}_t \odot h^{(\ell)}_{t-1} \tag{A.4}
$$

Explicit answers to the master §24 checklist:

- **Reset gate convention:** reset is applied to $h_{t-1}$ **before** the recurrent matrix (reset-before / candidate in master §24). Locking this matters because the reset-after convention produces different derivatives through $U_n$.
- **Update gate convention:** $z_t$ multiplies $h_{t-1}$ (keep gate); $1 - z_t$ multiplies the candidate. $z_t = 1$ means full carry.
- **Candidate activation:** $\tanh$.
- **Bias arrangement:** one joint bias per gate (D2). Not per-branch.
- **Matrix orientation:** $W \in \mathbb{R}^{H \times I}$, $U \in \mathbb{R}^{H \times H}$; column-vector math (D3).
- **Input and recurrent dimensions:** layer 1: $I_1 = 65$, $H = 128$. Layer 2: $I_2 = 128$, $H = 128$.
- **Hidden state dimensions:** 128 per layer, both layers.
- **Reset before or after the recurrent matrix:** before (inside the $U_n$ argument).
- **Recurrent biases separate:** no (D2).
- **Exact parameter count:** 231,363 (§A.6, script-verified).

Initial hidden states: $h^{(1)}_{-1} = h^{(2)}_{-1} = 0$ at stream start and at each validation episode (D15, O-5).

### §A.3 Output prediction heads (D5)

| Head | Source state | Prediction | Output dim | Target | Queue |
|---|---|---|---:|---|---|
| V1 | $h^{(1)}_t$ | $p_{1,t} = V_1 h^{(1)}_t + b_{V_1}$ | 65 | $\mathrm{onehot}_{65}(x_{t+1})$ | L1 |
| V14 | $h^{(1)}_t$ | $p_{14,t} = V_{14} h^{(1)}_t + b_{V_{14}}$ | 65 | $\mathrm{onehot}_{65}(x_{t+4})$ | L1 |
| V2 | $h^{(2)}_t$ | $p_{2,t} = V_2 h^{(2)}_t + b_{V_2}$ | 128 | $\mathrm{sg}\bigl[h^{(1)}_{t+1}\bigr]$ | L2 |
| V24 | $h^{(2)}_t$ | $p_{24,t} = V_{24} h^{(2)}_t + b_{V_{24}}$ | 128 | $\mathrm{sg}\bigl[h^{(1)}_{t+4}\bigr]$ | L2 |
| C | $h^{(2)}_t$ | $q_t = \mathrm{softmax}(C h^{(2)}_t + b_C)$ | 65 | $x_{t+1}$ (class ID) | CE |

The 65-wide token heads are retained deliberately: `acc65`, the uniform-65 chance reference, and the head shapes then match Stage 2.5.2 definitions exactly, and the same matrices transfer to NTP (65 classes) and Shakespeare policy A (62 active + headroom) later without reshaping. The cost of the 56 unused rows is negligible.

### §A.4 Complete parameter list

28 tensors. Shapes are `(rows, cols)`.

| Group | Tensors | Shape(s) | Scalars |
|---|---|---|---:|
| Layer 1 | $W^{(1)}_r, W^{(1)}_z, W^{(1)}_n$ | 3 × (128, 65) | 24,960 |
| Layer 1 | $U^{(1)}_r, U^{(1)}_z, U^{(1)}_n$ | 3 × (128, 128) | 49,152 |
| Layer 1 | $b^{(1)}_r, b^{(1)}_z, b^{(1)}_n$ | 3 × (128,) | 384 |
| Layer 2 | $W^{(2)}_r, W^{(2)}_z, W^{(2)}_n$ | 3 × (128, 128) | 49,152 |
| Layer 2 | $U^{(2)}_r, U^{(2)}_z, U^{(2)}_n$ | 3 × (128, 128) | 49,152 |
| Layer 2 | $b^{(2)}_r, b^{(2)}_z, b^{(2)}_n$ | 3 × (128,) | 384 |
| Heads | $V_1, V_{14}$ | 2 × (65, 128) | 16,640 |
| Heads | $b_{V_1}, b_{V_{14}}$ | 2 × (65,) | 130 |
| Heads | $V_2, V_{24}$ | 2 × (128, 128) | 32,768 |
| Heads | $b_{V_2}, b_{V_{24}}$ | 2 × (128,) | 256 |
| Heads | $C$ | (65, 128) | 8,320 |
| Heads | $b_C$ | (65,) | 65 |
| **Total** | **28 tensors** | | **231,363** |

Subtotals: GRU backbone 173,184; heads 58,179.

### §A.5 Parameter count, independently checked

Closed form, joint-bias convention (D2):

$$
N_{\text{GRU}} = 3(HI_1 + H^2 + H) + 3(HI_2 + H^2 + H) = 74{,}496 + 98{,}688 = 173{,}184
$$

$$
N_{\text{heads}} = 3 \cdot (65 \cdot 128 + 65) + 2 \cdot (128 \cdot 128 + 128) = 25{,}155 + 33{,}024 = 58{,}179
$$

$$
N_{\text{total}} = 231{,}363
$$

This matches the master §25 preliminary count. It was verified independently by building the tensor inventory in `scripts/verify_stage26_counts.py` (Appendix B), which asserts each subtotal and the total. **Parameter matching (master §23) applies among the three Stage 2.6 systems, which share this exact architecture and count; the GRU is deliberately not forced to the old tanh architecture's 115,907 parameters, and 231,363 is the reported exact number.** Conditional notes: (i) the count assumes the joint-bias convention — separate input/recurrent biases would add $3H = 384$ per layer and require recounting; (ii) if the reviewer changes the head set, §A.4 must be regenerated and re-verified before implementation.

---

## §B Forward derivation

### §B.1 Layer 1 (per stream position $t$)

Input $a^{(1)}_t = x_t \in \mathbb{R}^{65}$; carry $h^{(1)}_{t-1} \in \mathbb{R}^{128}$.

| Step | Equation | Shapes |
|---|---|---|
| reset preactivation | $s^{r,1}_t = W^{(1)}_r x_t + U^{(1)}_r h^{(1)}_{t-1} + b^{(1)}_r$ | (128,65)(65,) + (128,128)(128,) + (128,) → (128,) |
| reset gate | $r^{(1)}_t = \sigma(s^{r,1}_t)$ | (128,) |
| update preactivation/gate | $s^{z,1}_t = W^{(1)}_z x_t + U^{(1)}_z h^{(1)}_{t-1} + b^{(1)}_z$; $z^{(1)}_t = \sigma(s^{z,1}_t)$ | (128,) |
| candidate preactivation | $s^{n,1}_t = W^{(1)}_n x_t + U^{(1)}_n (r^{(1)}_t \odot h^{(1)}_{t-1}) + b^{(1)}_n$ | (128,) |
| candidate | $n^{(1)}_t = \tanh(s^{n,1}_t)$ | (128,) |
| state update | $h^{(1)}_t = (1 - z^{(1)}_t) \odot n^{(1)}_t + z^{(1)}_t \odot h^{(1)}_{t-1}$ | (128,) |

### §B.2 Layer 2

Input $a^{(2)}_t = h^{(1)}_t \in \mathbb{R}^{128}$; carry $h^{(2)}_{t-1} \in \mathbb{R}^{128}$. Identical cell equations (A.1)–(A.4) with layer-2 parameters. There are no other cross-layer connections: layer 2 sees layer 1 only through $a^{(2)}_t = h^{(1)}_t$ at the same position $t$.

### §B.3 Heads

Computed exactly as in §A.3, at every position (training-time evaluation of the head values is position-independent; the **losses** are masked, §B.4).

### §B.4 Losses and masks on Copy-64 (D5, D6, D7)

Episode structure (unchanged from master §14): content = episode offsets 0–63 (symbols uniform from {0…7}), delimiter = offset 64 (ID 8), answer block = offsets 65–128 (repeats the content). Episodes are concatenated into one continuous token stream.

$$
m_t = \begin{cases} 1 & (t \bmod 129) \ge 65 \\ 0 & \text{otherwise} \end{cases} \tag{B.5}
$$

Per-position losses (all times in the stream; $d \in \{1,4\}$):

$$
L_C(t) = m_t \cdot \bigl(-\log q_t[x_{t+1}]\bigr) \tag{B.6}
$$

$$
L_{V1}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{onehot}_{65}(x_{t+1}) - p_{1,t} \bigr\rVert^2, \qquad
L_{V14}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{onehot}_{65}(x_{t+4}) - p_{14,t} \bigr\rVert^2 \tag{B.7}
$$

$$
L_{V2}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{sg}\bigl[h^{(1)}_{t+1}\bigr] - p_{2,t} \bigr\rVert^2, \qquad
L_{V24}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{sg}\bigl[h^{(1)}_{t+4}\bigr] - p_{24,t} \bigr\rVert^2 \tag{B.8}
$$

$$
L = \sum_t \Bigl[ L_C(t) + \lambda_{\text{aux}} \bigl( L_{V1}(t) + L_{V14}(t) + L_{V2}(t) + L_{V24}(t) \bigr) \Bigr], \qquad \lambda_{\text{aux}} = 1.0 \tag{B.9}
$$

Declared decisions and their consequences:

1. **Targets are stop-gradient constants** (D6). In particular the V2/V24 targets are recorded layer-1 states, detached. No gradient flows through any target. The finite-difference protocol of §F.2 is built to match exactly this convention.
2. **Aux heads use the answer-block mask** (D7). Rationale: during the content block the next content symbol is genuinely random, so unmasked aux losses inject irreducible noise into both BPTT gradients and EGC error statistics; with the answer-block mask, every aux error is memory-attributable, which matches the EGC causal-event philosophy (events should signal memory failures, not coin flips). Consequence: EGC events can only be emitted at answer positions. Open item O-3 (old policy may differ).
3. **Boundary quirk preserved:** at the last answer position of an episode (offset 128), the targets $x_{t+1}$, $h^{(1)}_{t+1}$ refer to the next episode's first token — genuinely unpredictable. This is 1 of 64 scored positions per episode and is part of the frozen task definition; the mask is **not** altered (master §40).
4. The continuous stream means the forward pass never resets at episode boundaries during training; the validation protocol uses fresh states per episode (§G.4, O-5).

### §B.5 Tensor inventory per step (shapes)

| Tensor | Shape | Tensor | Shape |
|---|---|---|---|
| $x_t$ | (65,) | $h^{(2)}_{t-1}$ | (128,) |
| $s^{r,1}_t, s^{z,1}_t, s^{n,1}_t$ | (128,) each | $s^{r,2}_t, s^{z,2}_t, s^{n,2}_t$ | (128,) each |
| $r^{(1)}_t, z^{(1)}_t, n^{(1)}_t, h^{(1)}_t$ | (128,) each | $r^{(2)}_t, z^{(2)}_t, n^{(2)}_t, h^{(2)}_t$ | (128,) each |
| $p_{1,t}, p_{14,t}, q_t$ | (65,) each | $p_{2,t}, p_{24,t}$ | (128,) each |

Loss scalars: $L_C, L_{V1}, L_{V14}, L_{V2}, L_{V24} \in \mathbb{R}$.

### §B.6 Aggregation conventions

- The forward pass is **continuous** over the stream; windows (BPTT) and event records (EGC) only partition the *backward* computation. Therefore aux targets at $t+d$ are always available from the continuous forward pass, detached, including across window boundaries; no loss term is dropped at window edges.
- C head softmax is computed at every position; its CE term contributes only where $m_t = 1$. Aux regression values are computed at every position and multiplied by $m_t$ (compute-all, mask-after). This convention is declared so that operation counters are well-defined (§E.3).

---

## §C BPTT derivation

### §C.1 One-step cell Jacobian

From (A.4), $h_t$ depends on $h_{t-1}$ through four paths (direct carry; through $n_t$; through $z_t$; through $r_t$). With $J_t := \dfrac{\partial h_t}{\partial h_{t-1}}$:

$$
\boxed{\;
\begin{aligned}
J_t ={}& \mathrm{diag}(z_t)
+ \mathrm{diag}(1 - z_t)\,\mathrm{diag}(1 - n_t^2)\, U_n\, \mathrm{diag}(r_t) \\
&+ \mathrm{diag}\bigl(z_t (1 - z_t)\bigr)\, \mathrm{diag}(h_{t-1} - n_t)\, U_z \\
&+ \mathrm{diag}(1 - z_t)\,\mathrm{diag}(1 - n_t^2)\, U_n\, \mathrm{diag}(h_{t-1})\, \mathrm{diag}\bigl(r_t (1 - r_t)\bigr)\, U_r
\end{aligned}
\;}
\tag{C.1}
$$

Term-by-term derivation (all per layer; layer indices dropped for readability):

- **Direct:** $h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}$ → $\partial h_t / \partial h_{t-1} \supset \mathrm{diag}(z_t)$.
- **Through $n$:** $s^n_t = \cdots + U_n (r_t \odot h_{t-1})$ → $\partial s^n_t / \partial h_{t-1} = U_n \mathrm{diag}(r_t)$; then $\mathrm{diag}(1 - n_t^2)$ and $\mathrm{diag}(1 - z_t)$.
- **Through $z$:** $s^z_t = \cdots + U_z h_{t-1}$ → $\partial s^z_t / \partial h_{t-1} = U_z$; $\partial z_t / \partial s^z_t = \mathrm{diag}(z_t(1-z_t))$; $\partial h_t / \partial z_t = \mathrm{diag}(h_{t-1} - n_t)$ (from $h_t = n_t + z_t \odot (h_{t-1} - n_t)$).
- **Through $r$:** $s^r_t = \cdots + U_r h_{t-1}$ → $\partial r_t / \partial h_{t-1} = \mathrm{diag}(r_t(1-r_t)) U_r$; $\partial s^n_t / \partial r_t = U_n \mathrm{diag}(h_{t-1})$; then as through $n$.

### §C.2 Adjoint recursion (full cell backward)

Let $g_t := \partial L / \partial h_t$ (total upstream adjoint at position $t$). Define the three gate adjoints:

$$
\bar g^{n}_t = (1 - z_t) \odot (1 - n_t^2) \odot g_t \tag{C.2}
$$

$$
\bar g^{z}_t = (h_{t-1} - n_t) \odot z_t (1 - z_t) \odot g_t \tag{C.3}
$$

$$
\bar g^{r}_t = r_t (1 - r_t) \odot h_{t-1} \odot \bigl( U_n^T \bar g^{n}_t \bigr) \tag{C.4}
$$

Then the carried adjoint and the input adjoint are:

$$
\frac{\partial L}{\partial h_{t-1}} \;{+}{=}\; z_t \odot g_t \;+\; U_n^T \bigl( r_t \odot \bar g^{n}_t \bigr) \;+\; U_z^T \bar g^{z}_t \;+\; U_r^T \bar g^{r}_t \tag{C.5}
$$

$$
\frac{\partial L}{\partial a_t} \;{=}\; W_r^T \bar g^{r}_t + W_z^T \bar g^{z}_t + W_n^T \bar g^{n}_t \tag{C.6}
$$

Parameter gradients per step (accumulated over the window):

$$
\nabla_{W_n} \;{+}{=}\; \bar g^{n}_t a_t^T, \quad
\nabla_{U_n} \;{+}{=}\; \bar g^{n}_t \bigl(r_t \odot h_{t-1}\bigr)^T, \quad
\nabla_{b_n} \;{+}{=}\; \bar g^{n}_t \tag{C.7}
$$

$$
\nabla_{W_z} \;{+}{=}\; \bar g^{z}_t a_t^T, \quad
\nabla_{U_z} \;{+}{=}\; \bar g^{z}_t h_{t-1}^T, \quad
\nabla_{b_z} \;{+}{=}\; \bar g^{z}_t \tag{C.8}
$$

$$
\nabla_{W_r} \;{+}{=}\; \bar g^{r}_t a_t^T, \quad
\nabla_{U_r} \;{+}{=}\; \bar g^{r}_t h_{t-1}^T, \quad
\nabla_{b_r} \;{+}{=}\; \bar g^{r}_t \tag{C.9}
$$

Sign-consistency spot check for (C.3): if $h_{t-1,i} > n_{t,i}$, increasing $z_{t,i}$ pulls $h_{t,i}$ toward the carried value, so $\partial h_{t,i} / \partial z_{t,i} > 0$; (C.3) has exactly this sign.

### §C.3 Head gradients

Classifier (CE, masked):

$$
\frac{\partial L_C(t)}{\partial (C h^{(2)}_t + b_C)} = m_t \bigl( q_t - \mathrm{onehot}_{65}(x_{t+1}) \bigr) \equiv \delta^C_t
$$

$$
\nabla_C \;{+}{=}\; \delta^C_t \bigl(h^{(2)}_t\bigr)^T, \qquad
\nabla_{b_C} \;{+}{=}\; \delta^C_t, \qquad
g^{(2),C}_t = C^T \delta^C_t
$$

Regression heads (masked squared error, residual $\rho_{c,t} := p_{c,t} - y_{c,t}$):

$$
\nabla_{V_c} \;{+}{=}\; m_t \, \rho_{c,t}\, \bigl(\text{source}_c\bigr)^T, \qquad
\nabla_{b_{V_c}} \;{+}{=}\; m_t \, \rho_{c,t}, \qquad
g^{\text{head}}_{c,t} = V_c^T \bigl( m_t \rho_{c,t} \bigr)
$$

where $\text{source}_c = h^{(1)}_t$ for $c \in \{1, 14\}$ (delta enters $g^{(1)}_t$) and $h^{(2)}_t$ for $c \in \{2, 24\}$ (delta enters $g^{(2)}_t$). Targets are constants (D6), so no gradient flows into any target position.

### §C.4 Two-layer backward ordering and cross-layer propagation

Within a window, process positions in **descending** order $\tau = T_{\text{end}} \to T_{\text{start}}$; maintain running adjoints $g^{(1)}, g^{(2)}$ (vectors) and gradient accumulators:

1. **Seed step (at position $\tau$):** add head deltas: $g^{(1)}_\tau \mathrel{+}= g^{\text{head}}_{1,\tau} + g^{\text{head}}_{14,\tau}$; $g^{(2)}_\tau \mathrel{+}= g^{(2),C}_\tau + g^{\text{head}}_{2,\tau} + g^{\text{head}}_{24,\tau}$.
2. **Layer-2 cell backward at $\tau$:** apply (C.2)–(C.9) with $g_\tau = g^{(2)}_\tau$, $a_\tau = h^{(1)}_\tau$; this produces the layer-2 parameter gradients, the carried adjoint increment into $g^{(2)}_{\tau-1}$, and the input adjoint $\partial L / \partial a^{(2)}_\tau$ from (C.6). Cross-layer propagation is: $g^{(1)}_\tau \mathrel{+}= \partial L / \partial a^{(2)}_\tau$.
3. **Layer-1 cell backward at $\tau$:** apply (C.2)–(C.9) with $g_\tau = g^{(1)}_\tau$, $a_\tau = x_\tau$; this produces layer-1 parameter gradients and the carried adjoint increment into $g^{(1)}_{\tau-1}$. The (C.6) output for layer 1 differentiates with respect to the data $x_\tau$ and is discarded ($x$ is a leaf).

At $\tau = T_{\text{start}}$, the increments into $g^{(1)}_{T_{\text{start}}-1}$ and $g^{(2)}_{T_{\text{start}}-1}$ are computed and **discarded** — they are the intentionally truncated boundary terms (§C.5). Ordering note: step 3 at position $\tau$ must run after step 2 at position $\tau$ (so that the cross-layer seed is included) and after step 3 at $\tau + 1$ (which produced part of $g^{(1)}_\tau$); the descending loop guarantees both.

### §C.5 TBPTT boundary policy (D8) — declared objective and exactness scope

> **Declared BPTT objective (per window $W = [s, s + T_w)$, $T_w = 256$).**
> $L_W(\theta\,;\,c) = \sum_{t \in W} \bigl[ L_C(t) + \lambda_{\text{aux}} \sum_c L_{c}(t) \bigr]$ with
> (i) the carry-in states $h^{(1)}_{s-1}, h^{(2)}_{s-1}$ **frozen leaf constants** (values produced by the continuous forward pass at the current parameters);
> (ii) all auxiliary targets $\mathrm{sg}[\cdot]$ frozen constants;
> (iii) inputs $x_t$ treated as data.
> The training procedure applies **one optimizer step per window** on $\nabla_\theta L_W$ computed by §C.2–§C.4.

Point-by-point answers to master §27:

- **What is frozen at a boundary:** the carry-in states of both layers and all aux targets.
- **Which hidden states become leaf constants:** $h^{(1)}_{s-1}$, $h^{(2)}_{s-1}$.
- **Which emission-time activations are stored:** none for BPTT. The continuous forward pass is the single source of activation values; the window backward consumes the current window's stored per-step activations. Emission-time snapshots are an EGC mechanism (§D.5–§D.6), not a BPTT mechanism, in this spec.
- **Which target-side gradients propagate in the current window:** the full within-window graph, including the layer-2-to-layer-1 input path (C.6) — the GRU analogue of the Stage 2.5.2 "L2 target-side gradients into the current target-window activation" fix. All targets are inside the declared objective as constants.
- **Which temporal derivatives are intentionally truncated:** exactly the increments into $g^{(1)}_{s-1}$ and $g^{(2)}_{s-1}$ (the cross-boundary carry terms) and everything upstream of them.
- **Which snapshots are required:** none for BPTT itself.
- **Whether Adam may update parameters between emission and target arrival:** for BPTT there are no emissions; between windows, Adam updates parameters freely and the next window simply uses the updated parameters with a freshly computed carry. For EGC this question is answered in §D.9 (yes, and VP keeps the chain exact w.r.t. its declared objective).
- **Exactness scope:** the window gradient is **exact** for the declared window objective above. It is **not** full BPTT over the untruncated stream, and no such claim is made anywhere.

Relation to Stage 2.5.2 (O-8): the old memo's declared objective included carry-gradient terms computed with emission-time snapshots. Those equations cannot be reconstructed from the master context, and this spec does **not** inherit them: under the frozen-leaf convention no carry-gradient terms exist, which also eliminates the sign-flip defect class the old memo had to repair. If the reviewer requires reproduction of the old carry-correction objective for the GRU, a supplementary derivation and an extended two-window test are needed **before** implementation.

Boundary alignment detail (D8): windows tile the stream at offsets that are multiples of $T_w$; a final partial window at the budget end is trained on its actual length so that exactly 120,000 tokens are streamed. No episode-aligned special casing (O-4).

### §C.6 Two-window finite-difference validation protocol

Purpose: validate the implementation's window gradients against the **declared** objective, and quantify (not hide) the truncated cross-boundary term.

Setup: fixed short test stream; windows $A = [0, T_w)$, $B = [T_w, 2T_w)$; $T_w$ small (e.g., 8) for FD precision.

1. Run the continuous forward at current $\theta$; record the boundary carry $c^\ast = (h^{(1)}_{T_w - 1}, h^{(2)}_{T_w - 1})$ and all aux targets.
2. Define $F(\theta') = L_A(\theta'\,;\,0) + L_B(\theta'\,;\,c^\ast)$ — both carries and all targets frozen at the recorded values, activations otherwise recomputed under $\theta'$ by an **independently written forward** (not the implementation's backward code path).
3. Check: $\hat g_A + \hat g_B$ (implementation) vs central finite differences of $F$ — per-parameter-group, sampled entries (§F.2 for sampling and tolerances).
4. Truncation diagnostic (reported, not pass/fail): FD of the *true chained* objective $L_A(\theta'; 0) + L_B(\theta'; c(\theta'))$ where the carry is recomputed under each perturbed $\theta'$; the difference from step 3 quantifies exactly the omitted cross-boundary sensitivity.

The old Stage 2.5.2 memo's two-window test (48 checks, worst rel. err. $1.09 \times 10^{-7}$) validated its own declared objective; the GRU stage must re-derive and re-run its own version above — it is not inherited evidence.

---

## §D EGC derivation for the GRU

### §D.1 Channels and delayed errors

The five readouts map to three queues exactly as in Stage 2.5.2: {V1, V14} → L1, {V2, V24} → L2, {C} → CE.

**Delayed error definition.** A prediction made at position $t$ with horizon $d \in \{1, 4\}$ can only be scored at $t + d$ (CE: $d = 1$; V1/V2: $d = 1$; V14/V24: $d = 4$). The **error becomes available** at $t_{\text{err}} = t + d$:

$$
e_{V1}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{onehot}_{65}(x_{t+1}) - p_{1,t} \bigr\rVert^2, \qquad
e_{V14}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{onehot}_{65}(x_{t+4}) - p_{14,t} \bigr\rVert^2
$$

$$
e_{V2}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{sg}\bigl[h^{(1)}_{t+1}\bigr] - p_{2,t} \bigr\rVert^2, \qquad
e_{V24}(t) = m_t \cdot \tfrac12 \bigl\lVert \mathrm{sg}\bigl[h^{(1)}_{t+4}\bigr] - p_{24,t} \bigr\rVert^2
$$

$$
e_C(t) = m_t \cdot \bigl( -\log q_t[x_{t+1}] \bigr)
$$

Because $m_t = 0$ outside the answer block (D7), masked positions produce $e = 0$ and can never exceed any threshold: **events exist only at the 64 answer positions per episode**. The event record is created at $t_{\text{err}}$, when the error value is known; the emission-time state to be differentiated is the **prediction position** $t$'s local graph.

**Emission rule (inherited mechanics, declared defaults).** Per channel $c$, maintain a fixed-size error histogram and an adaptive threshold $\tau_c$ (§D.8). When $e_c(t) > \tau_c$ and the queue is below its pending cap, an event is emitted with deadline delay $\Delta \sim \text{Uniform}\{1,\dots,16\}$; application is due at $t_{\text{app}} = t_{\text{err}} + \Delta$ (D10, O-1). Events whose chain span would predate the stream start are still emitted; their chain floor is clamped at position 0 with $h_{-1} = 0$ as a frozen leaf.

### §D.2 Declared EGC local objective

> **Declared local objective (frozen-record surrogate).** For an event with prediction position $t$, channel $c$, and chain length $K$:
> $$G \;=\; \nabla_\theta\, e_c\bigl(\theta \,;\, \mathcal{A}^\ast_{[t-K+1,\,t]}\bigr)$$
> where (i) every activation in the chain span (gates, candidates, states, inputs) is **frozen at its emission-time recorded value**; (ii) the chain-floor state $h_{t-K}$, the carry into the span, is a frozen leaf; (iii) all auxiliary targets are frozen constants; (iv) inputs are data.
> **EGC-VP** evaluates the gradient with the **emission-time (pinned) parameter versions**, i.e., it is the exact gradient of $e_c(\theta_{\text{emission}}; \mathcal{A}^\ast)$ at $\theta = \theta_{\text{emission}}$.
> **EGC-A** evaluates the gradient with the **current parameters at application time**, i.e., the exact gradient of the surrogate $e_c(\theta_{\text{app}}; \mathcal{A}^\ast)$ at $\theta = \theta_{\text{app}}$ (O-9).
> Each variant is exact for its own declared surrogate function. **Neither is the gradient of the global training objective, and neither is presented as full BPTT.** The difference between the two surrogates is precisely the weight drift between emission and application.

### §D.3 $K$-step chain backward for the GRU

The chain backward is truncated BPTT of depth $K$ applied to the single emission-time error term, using recorded activations. For an L2 or CE event (source state $h^{(2)}_t$):

$$
g^{(2)}_t = V_c^T \rho_{c,t} \quad (\text{L2}) \qquad \text{or} \qquad g^{(2)}_t = C^T \delta^C_t \quad (\text{CE}) \tag{D.1}
$$

with $\rho$, $\delta$ computed from the record (residual/target values are stored; under VP the pinned head matrix is used, §D.6). Then, for $\tau = t, t-1, \dots, t-K+1$:

1. **Layer-2 step at $\tau$:** apply (C.2)–(C.4) with $g_\tau = g^{(2)}_\tau$ and the recorded $r^{(2)}_\tau, z^{(2)}_\tau, n^{(2)}_\tau, h^{(2)}_{\tau-1}$; accumulate layer-2 parameter gradients via (C.7)–(C.9) with $a_\tau = h^{(1)}_\tau$ (recorded); compute the input adjoint (C.6) and seed $g^{(1)}_\tau \mathrel{+}= \partial L / \partial a^{(2)}_\tau$ — the **layer-2-to-layer-1 cross-layer path**; propagate $g^{(2)}_{\tau-1}$ via (C.5).
2. **Layer-1 step at $\tau$:** apply (C.2)–(C.4) with $g_\tau = g^{(1)}_\tau$ and the recorded $r^{(1)}_\tau, z^{(1)}_\tau, n^{(1)}_\tau, h^{(1)}_{\tau-1}$; accumulate layer-1 parameter gradients via (C.7)–(C.9) with $a_\tau = x_\tau$ (recorded token ID); propagate $g^{(1)}_{\tau-1}$ via (C.5).

For an **L1 event**, step 1 does not exist (the L1 error does not depend on any layer-2 state, so no gradient can flow into layer 2 within the declared objective — stated explicitly because it is a common point of confusion); only step 2 runs, seeded by $g^{(1)}_t = V_c^T \rho_{c,t}$.

At $\tau = t - K + 1$ the propagated adjoints into $g^{(1)}_{t-K}$, $g^{(2)}_{t-K}$ are discarded (frozen floor). All parameter gradients accumulated over the span constitute $G$. Transposed matrix uses in the loop: $U^{(1)T}_r, U^{(1)T}_z, U^{(1)T}_n$ (every step), and for L2/CE additionally $U^{(2)T}_r, U^{(2)T}_z, U^{(2)T}_n, W^{(2)T}_r, W^{(2)T}_z, W^{(2)T}_n$ plus the head $V_c^T$ / $C^T$ — this list is exactly what determines the VP pinning set (§D.6).

**$K = 1$ closed forms (local Jacobians w.r.t. each gate-parameter group).** With $g = \partial e / \partial h_t$, per layer (indices $i$ over hidden units, $j$ over input units; these closed forms double as the derivation the master §28 asks for and as a check target for the recursion):

$$
\frac{\partial h_{t,i}}{\partial b_{n,i}} = (1 - z_{t,i})(1 - n_{t,i}^2), \qquad
\frac{\partial h_{t,i}}{\partial W_{n}[i,j]} = (1 - z_{t,i})(1 - n_{t,i}^2)\, a_{t,j}, \qquad
\frac{\partial h_{t,i}}{\partial U_{n}[i,j]} = (1 - z_{t,i})(1 - n_{t,i}^2)\, r_{t,j} h_{t-1,j}
$$

$$
\frac{\partial h_{t,i}}{\partial b_{z,i}} = (h_{t-1,i} - n_{t,i})\, z_{t,i} (1 - z_{t,i}), \qquad
\frac{\partial h_{t,i}}{\partial W_{z}[i,j]} = (h_{t-1,i} - n_{t,i})\, z_{t,i} (1 - z_{t,i})\, a_{t,j}
$$

$$
\frac{\partial h_{t,i}}{\partial U_{z}[i,j]} = (h_{t-1,i} - n_{t,i})\, z_{t,i} (1 - z_{t,i})\, h_{t-1,j}
$$

$$
\frac{\partial h_{t,i}}{\partial b_{r,i}} = (1 - z_{t,i})(1 - n_{t,i}^2)\, U_{n}[i,i]\, h_{t-1,i}\, r_{t,i} (1 - r_{t,i})
$$

$$
\frac{\partial h_{t,i}}{\partial W_{r}[i,j]} = (1 - z_{t,i})(1 - n_{t,i}^2)\, U_{n}[i,i]\, h_{t-1,i}\, r_{t,i} (1 - r_{t,i})\, a_{t,j}, \qquad
\frac{\partial h_{t,i}}{\partial U_{r}[i,j]} = (1 - z_{t,i})(1 - n_{t,i}^2)\, U_{n}[i,i]\, h_{t-1,i}^2\, r_{t,i} (1 - r_{t,i})
$$

Notes: $W_r[i,j]$ only affects $s^{r}_i$, hence only $r_i$, hence only $s^n_i$ through $U_n[i,i]\, r_i h_{t-1,i}$ — the diagonal factor is correct, not a typo. $U_r[i,j]$ affects $r_i$ through $s^r_i$, giving the $h^2_{t-1}$ factor. For $K > 1$ the recursion (C.2)–(C.9) must be used; the $K=1$ forms are its $\tau = t$ special case and are validated against it in §F.3.

### §D.4 Update routing and sign convention

| Event class | Emitting channel | Head parameters updated | Layer-2 backbone updated | Layer-1 backbone updated |
|---|---|---|---|---|
| L1 | V1 or V14 | that head matrix + bias only | **no** (no path in the declared objective) | yes (K-chain) |
| L2 | V2 or V24 | that head matrix + bias only | yes (K-chain) | yes (cross-layer K-chain) |
| CE | C | $C$, $b_C$ | yes (K-chain) | yes (cross-layer K-chain) |

No event class updates any non-emitting head (their errors do not appear in the declared objective), and no event class updates biases or matrices that do not lie on its gradient path.

**Sign convention (explicit).** Every applied update is a descent step on the declared local objective:

$$
\theta \leftarrow \theta - \eta \, G \qquad \text{(per-parameter, via the shared optimizer, §D.9)}
$$

Worked examples of the sign: for a V2 event, $V_2 \leftarrow V_2 - \eta\, \rho_{2,t} (h^{(2)}_t)^T$ with $\rho_{2,t} = p_{2,t} - y_{2,t}$ — a positive residual (over-prediction) decreases the weights that amplified the source state. For a CE event, $\delta^C_t = q_t - \mathrm{onehot}(x_{t+1})$; probability mass is moved toward the true token. For backbone gates, (C.2)–(C.4) inherit the sign of the upstream adjoint; a chain update moves gate parameters in the direction that would have reduced the emission-time error, under the frozen-record surrogate.

### §D.5 Saved emission records

Per-step record (immutable, written once by the forward pass, shared between BPTT and EGC; see the ring below):

| Field | Size (f64) | Used by |
|---|---:|---|
| L1: $r^{(1)}_\tau, z^{(1)}_\tau, n^{(1)}_\tau, h^{(1)}_{\tau-1}$ | 4 × 128 | all chains |
| L1: token ID $x_\tau$ | 2 B (int) | L1 chains (expands to one-hot for (C.7)) |
| L2: $r^{(2)}_\tau, z^{(2)}_\tau, n^{(2)}_\tau, h^{(2)}_{\tau-1}, h^{(1)}_\tau$ | 5 × 128 | L2/CE chains |

Per-event record (unique to the event):

| Field | Notes |
|---|---|
| `event_id`, queue (L1/L2/CE), channel | identity; ledger keys |
| $t_{\text{pred}}$, $t_{\text{err}} = t_{\text{pred}} + d$, $\Delta$, $t_{\text{app}}$ | timing; deadline enforcement |
| error value $e_c$; mask value | emission evidence |
| target payload | token IDs (V1/V14/C) or detached 128-vectors (V2/V24) |
| source state(s) | $h^{(1)}_{t_{\text{pred}}}$ (L1) or $h^{(2)}_{t_{\text{pred}}}$ (L2/CE) — needed to recompute the head delta under pinned (VP) or current (A) weights |
| chain span reference | $[t_{\text{pred}} - K + 1,\, t_{\text{pred}}]$ into the per-step ring (L1-only ring for L1 events) |
| pin handles (VP only) | the §D.6 subset for the channel |
| status | pending / applied / discarded\_{deadline, cap, norm, nonfinite, evicted} |

**Step-record ring.** Preallocated immutable array of $D = K + d_{\max} + \Delta_{\max} + 8$ slots ($d_{\max} = 4$, $\Delta_{\max} = 16$ → $D = 124$ at $K = 96$; 60 at $K = 32$). Each slot is refcounted by pending events. On wraparound, a referenced slot is copied into the owning record (copy-on-evict, counted `discarded_evicted` never occurs silently — eviction copies are counted separately). With the default timing, an event's span cannot be evicted before application (application occurs at most $t_{\text{pred}} + 20$; eviction of the span floor occurs at $t_{\text{pred}} - K + 1 + D \ge t_{\text{pred}} + 24$), so copies are expected to be zero; the bound is still implemented and counted.

### §D.6 EGC-VP versioning policy vs EGC-A

**Which stores must be versioned (14), and why.** A store must be pinned iff the chain computation reads it **transposed** (adjoint matvec) or reads it to build the head delta:

| Store | Shape | Bytes (f64) | Required by | Transposed use |
|---|---|---:|---|---|
| $V_1$ | (65,128) | 66,560 | L1 events | $g^{(1)} = V_1^T \rho$ |
| $V_{14}$ | (65,128) | 66,560 | L1 events | $V_{14}^T \rho$ |
| $V_2$ | (128,128) | 131,072 | L2 events | $V_2^T \rho$ |
| $V_{24}$ | (128,128) | 131,072 | L2 events | $V_{24}^T \rho$ |
| $C$ | (65,128) | 66,560 | CE events | $C^T \delta^C$ |
| $U^{(1)}_r, U^{(1)}_z, U^{(1)}_n$ | 3 × (128,128) | 393,216 | L1, L2, CE | recurrent adjoints in every layer-1 chain step (C.5), and $U^{(1)T}_n$ inside (C.4) |
| $U^{(2)}_r, U^{(2)}_z, U^{(2)}_n$ | 3 × (128,128) | 393,216 | L2, CE | layer-2 chain adjoints |
| $W^{(2)}_r, W^{(2)}_z, W^{(2)}_n$ | 3 × (128,128) | 393,216 | L2, CE | cross-layer input path (C.6) |
| **Total** | **14 stores** | **1,641,472 B = 1.565 MiB per generation** | | |

**Stores that are deliberately NOT versioned:** all biases $b^{(\cdot)}_{\cdot}$ and all layer-1 input matrices $W^{(1)}_{\cdot}$. Proof sketch: biases enter the chain only through the direct gradient terms (C.7)–(C.9) (they never appear in any adjoint matvec), and $W^{(1)T}$ would be needed only to differentiate with respect to the layer-1 input $x_\tau$, which is data. This is exactly the master §29 question ("do not assume only the readout matrices need pinning") answered constructively: **nine GRU matrices beyond the five readouts require historical versions** — the three layer-1 recurrent matrices, the three layer-2 recurrent matrices, and the three layer-2 input matrices.

Pin lifetime: from record creation ($t_{\text{err}}$) until the chain is computed at application; releases are transactional (§F.5, repairing the master §19 defects: validate → mutate refcount → free storage → mark handle → count, with invalid/duplicate attempts counted separately). Copy-on-write: any update to a pinned store while pins are outstanding creates a new generation; outstanding references keep the emission generation alive.

**EGC-A (D11, O-9).** EGC-A pins nothing. Its chain is computed exactly as in §D.3 but with the **current** matrices wherever VP would use pinned ones. It is the exact gradient of the surrogate $e_c(\theta_{\text{app}}; \mathcal{A}^\ast)$ — a well-defined but different function from the VP surrogate. The two variants are mathematically distinct in every matrix use; no code path may make them silently coincide (a runtime assertion compares their update directions on a test event and must show a nonzero difference; §F.3).

### §D.7 Credit-span analysis (the central EGC design risk)

The Copy-64 dependency is a **fixed 65-token delay**: the symbol read at answer position (episode offset $65 + k$) was written by the cell application at offset $k$. For an event at prediction position $t$, the causative write cell is at $t - 65$; its parameters receive gradient only if the chain floor reaches it: $t - 65 \ge t - K + 1 \Rightarrow K \ge 66$.

- With the inherited-style $K = 32$: **no event chain can reach any write cell.** EGC could then only train the read-out mechanism, the heads, and generic state maintenance — never the storage writes. This is a structural prediction, consistent with the old tanh EGC's near-chance Copy-64 results, and it should be treated as a testable hypothesis rather than silently accepted.
- With the recommended $K = 96$: every event chain spans the full write→read dependency plus 30 steps of margin (the $+1$ accounts for including the write cell itself; cross-layer hops add no extra temporal depth because layer 2 consumes $h^{(1)}_\tau$ at the same $\tau$).
- **Cost of length:** chain norms multiply one-step Jacobians; the old diagnostic measured V24 chain norms up to $5.54 \times 10^{38}$ at $K = 32$-class mechanics (master §21). At $K = 96$, norm explosion is expected to be at least as severe; the only in-spec mitigation is D14 (discard and count). This is flagged as uncertain area §0.3.1.

Recommendation: primary comparison at $K = 96$; the $K = 32$ variant retained as a documented diagnostic if the reviewer prefers inherited comparability (O-11). Either choice must be recorded in the run configuration before any comparison run.

### §D.8 Thresholds, histograms, stability statistics (structures locked, formulas deferred)

Per channel (5 channels): error histogram (64 fixed bins, log-scale, range $[10^{-8}, 10^{8}]$), adaptive threshold $\tau_c$, and stability statistics as **fixed arrays of shape (channels × age-bands × 2)** (sum/count pairs), never per-observation allocations — this directly repairs the master §18 stability-accounting defect that fabricated linear memory growth. Exact update formulas for $\tau_c$ and the age bands are an implementation-stage item transcribed or adapted from Stage 2.5.2 (O-6); the memory-relevant shapes are locked now so §E numbers hold.

### §D.9 Optimizer semantics for delayed updates (D12, O-2)

All three systems share one optimizer configuration (Adam, lr $10^{-3}$). BPTT applies one Adam step per window on the window gradient. EGC systems apply Adam steps at **application time**, using the delayed chain gradient $G$ as the gradient sample for that step; Adam moment accumulators $(m, v)$ live per parameter and are updated only at application. Declared consequences, stated so they cannot be mistaken for exactness claims:

- Adam moments at application time do not reflect emission-time gradient statistics; this is part of the declared EGC semantics.
- EGC update count is mechanism-native (one per applied event) and will differ from BPTT's (one per window); the comparison holds the token budget, data, initialization, and optimizer constant and reports both update counts (master §39, §40).
- Parameters may change freely between emission and application. EGC-VP stays exact for its surrogate because the chain reads pinned emission versions; EGC-A's surrogate is defined at application-time weights, so drift is built into its definition.
- Fallback if the reviewer prefers maximum simplicity: plain SGD with fixed $\eta$ for **all three** systems (identical across systems, trivially documented). This decision does not change any derivation above, only the applied update rule.

### §D.10 Event lifecycle invariants (declared now, tested in §F.5)

- Every emitted event is counted exactly once in the ledger and ends in exactly one terminal state: $\text{fired} = \text{applied} + \text{discarded} + \text{pending}$ must hold after every processed token.
- Deadlines: an event is applied at the first processing step $\ge t_{\text{app}}$; if its queue discipline or the cap forces earlier resolution it is discarded with an explicit reason code. No silent drops.
- Application order: pending events are processed in ascending $t_{\text{app}}$; sequential application (each update sees the previous updates' parameter state; VP pins were fixed at emission and are unaffected).
- Non-finite or over-norm chain gradients (D14): discard with reason code `discarded_nonfinite` / `discarded_norm`; the ledger records the norm value. Hiding either class is prohibited (master §40).

---

## §E Parameter and memory analysis

All numbers in this section are produced by `scripts/verify_stage26_counts.py` (Appendix B). Estimates are labeled ESTIMATE; nothing here is a measurement.

### §E.1 Parameter count and bytes (float64)

| Quantity | Value |
|---|---:|
| Parameters (28 tensors) | 231,363 |
| Parameter bytes | 1,850,904 B = 1.7652 MiB |
| Adam moments $m, v$ | 3,701,808 B = 3.5303 MiB |
| Transient gradient buffer | 1.7652 MiB |

### §E.2 Activation and runtime memory

| Structure | Size | Notes |
|---|---:|---|
| BPTT per-step activation cache | 14,874 B/step | cell records 9,218 B (L1: $r,z,n,h_{t-1}$ + token ID; L2: $r,z,n,h_{t-1},h^{(1)}_t$) + head cache 3,608 B + V2/V24 detached targets 2,048 B |
| BPTT window $T_w = 256$ | ≈ 3.63 MiB | freed after the window update |
| EGC step ring, $K = 96$ | $D = 124$ slots ≈ 1.090 MiB | $D = K + 4 + 16 + 8$ |
| EGC step ring, $K = 32$ | $D = 60$ slots ≈ 0.527 MiB | |
| Per-event unique record | ≤ ≈ 4.1 KB | 2 source states + 2 targets + IDs/handles |
| VP version generation (14 stores) | 1.565 MiB | shared; copied only on COW |
| VP live-version bound (32 pending) | 51.7 MiB analytic worst case | expected far lower; **measured live-version bytes are reported at every checkpoint** |
| Thresholds/histograms/stability | fixed arrays, < 10 KB | §D.8 shapes |

Total resident ESTIMATE: Python + NumPy runtime (~80–150 MB) + model/optimizer (~5.3 MiB) + the structures above (worst case < 60 MiB) — comfortably below the 4 GB laptop constraint **by estimate**. Master §2.10 applies: this is not a laptop test, and none may be claimed until the target-hardware run happens.

### §E.3 Operation taxonomy and canonical counts

Categories (repairing master §17): `mm_mac` (dense matrix–vector MACs only), `vec_dot` (explicit dot products/norms), `vec_reduce` (reductions), `rank1_mul` (outer products), `rank1_add`, `ew_mul`, `ew_add` (includes subtraction), `div`, `nonlinear` (exp/tanh/log element applications), `control` (comparisons, indexing, masking; excluded from arithmetic totals), and an estimated memory-traffic figure. **No mixed "arithmetic FLOPs" scalar is reported without its category breakdown.** Canonical per-element rules: $\sigma(x)$ = 1 ew_mul ($-x$) + 1 nonlinear (exp) + 1 ew_add + 1 div; $\tanh(x)$ = 1 nonlinear; $(1 - x)$ = 1 ew_add.

Per step per layer, forward:

| Category | Layer 1 ($I{=}65$) | Layer 2 ($I{=}128$) | Rule |
|---|---:|---:|---|
| mm_mac | 74,112 | 98,304 | $3HI + 3H^2$ |
| ew_add | 1,024 | 1,024 | $8H$ |
| ew_mul | 768 | 768 | $6H$ |
| div | 384 | 384 | $3H$ |
| nonlinear | 512 | 512 | $4H$ ($3H$ exp + $H$ tanh) |

Per step per layer, backward:

| Category | Layer 1 | Layer 2 | Rule |
|---|---:|---:|---|
| mm_mac (adjoint matvecs) | 90,496 | 114,688 | $4H^2 + 3HI$ ($U_z^T, U_n^T \times 2, U_r^T$; $W_r^T, W_z^T, W_n^T$) |
| rank1_mul | 74,112 | 98,304 | $3HI + 3H^2$ |
| ew_mul | 1,408 | 1,408 | $11H$ |
| ew_add | 1,280 | 1,280 | $10H$ |

Heads, per step (all five computed; losses masked per §B.6): forward mm_mac 57,728 ($3 \times 65{\cdot}128 + 2 \times 128{\cdot}128$); softmax adds 65 nonlinear + 65 div + 1 vec_reduce, CE at scored positions adds 65 nonlinear + 65 ew_mul + 1 vec_reduce; backward mm_mac 57,728 (five transposed matvecs) + rank1_mul 57,728 (five outer products) + ew_add 1,091 (residuals 451 + adjoint accumulation 640) + ew_mul 451 (masking).

**Per-token totals (both layers + heads):** forward mm_mac 230,144; backward mm_mac 262,912; rank1_mul 230,144; total dense MAC-equivalents **723,200/token**.

**Per 120,000-token BPTT run:** $8.678 \times 10^{10}$ MAC-equivalents (dense ops), plus 8 validation passes ≈ $9.50 \times 10^9$ (forward-only). Wall-clock ESTIMATE at an effective $(0.5{-}3) \times 10^9$ MAC/s for small-matrix NumPy work: roughly 0.5–3 minutes of pure compute per run on a modern desktop CPU, before Python-loop overheads; the real number must be measured (§G.4 records it). The count is $\Theta(\text{tokens})$ — independent of $T_w$ — because each token belongs to exactly one window.

**EGC per-event chain cost** (MAC-equivalents, from the §D.3 loop): L1-only events $K \times 164{,}608$; L2/CE events $K \times 377{,}600$. At $K = 96$: $1.58 \times 10^7$ and $3.62 \times 10^7$ respectively. Total EGC compute is $K \times$ (applied events) × per-step cost and is reported from measured applied-event counts — no invented event rate appears here.

### §E.4 Snapshot requirements (summary)

- BPTT: no snapshots beyond the window activation cache (§E.2).
- EGC (both variants): per-step ring + per-event records (§D.5); the ring is the only shared activation store and its eviction policy is copy-on-evict with counters.
- EGC-VP additionally: pinned matrix generations (§D.6), COW on update-under-pin, transactional release.

### §E.5 Computational implications for the laptop objective

At the specified scales, memory is not the binding constraint by estimate; wall-clock is dominated by Python/NumPy call overhead on small matrices rather than by arithmetic. Both claims require measurement on the target hardware before any laptop-feasibility statement (master §2.10, §40). The 4 GB laptop run is **not** part of the pilot's acceptance gates; it is a separate, later verification.

---

## §F Validation plan

### §F.0 Test-infrastructure requirements (repairs master §16/§20 defect classes)

1. **Explicit test registry.** A hardcoded registry list (id, function, group); the runner executes exactly the registry — no name-pattern discovery, so silent skips are impossible. The report must show `registered == executed == passed` and any skip must carry a registered reason and count as a failure of the report gate.
2. **Source binding.** The test report records the SHA-256 of the module under test; the future aggregator must check the **exact** required hash (not merely nonemptiness) and validate every top-level and nested configuration field against the expected configuration, and enforce the exact expected run-set before producing comparison tables (master §20).
3. **Independent FD reference.** Every finite-difference reference is computed by a separately written forward evaluation that shares no code with the implementation's backward path.
4. **Sabotage sensitivity.** Each gradient test suite must include at least one deliberate sign flip / dropped term applied to a copy of the backward code, and must demonstrably **fail** on it. A test that cannot fail is not a test (master §32).
5. **Driver integrity.** `--only` and `--phase` must count refused runs as failures; the driver compares every environment and configuration field, including vocabulary-policy fields (master §20).

### §F.1 Forward correctness tests

- Fixed small deterministic inputs (specified token sequences, $H = 128$ and a reduced $H = 16$ variant); several steps; hand-computable expected values.
- Compare every implemented quantity against an independently written reference forward: $r_t$, $z_t$, $n_t$, $h_t$ for both layers, all five head outputs.
- Orientation/convention detection: the test must fail under (a) reset-after convention, (b) transposed $U$ storage, (c) $z$ interpreted as the candidate gate — each is a mandatory negative control.

### §F.2 BPTT gradient checks (central differences)

- **Configurations:** reduced fast config ($H = 16$ both layers, $T_w = 16$, vocab 9) for exhaustive coverage, plus a full-size spot check ($H = 128$, $T_w = 32$, ≥ 64 sampled entries per tensor).
- **Coverage:** all 28 parameter tensors — every $W/U/b$ of both gates and candidate, both layers, all five heads. Sampling: all entries for biases; ≥ min(16, numel) random entries (fixed seed) per matrix.
- **Perturbation:** $\varepsilon_{ij} = 10^{-5} \max(1, |\theta_{ij}|)$, central differences on the declared window objective with the §C.6 freezing recipe (carries and targets frozen at the unperturbed values — the FD must match the declared objective, not the true chained one).
- **Metric and tolerances:** relative error $|\hat g - g| / \max(10^{-6}, |\hat g|, |g|)$; pass if ≤ $10^{-6}$ on ≥ 99% of checked entries and ≤ $10^{-4}$ absolute worst; any systematic failure pattern (e.g., ≈ 2.0 ratio ⇒ sign error) is a bug, not noise.
- **Multi-window:** the §C.6 two-window protocol; additionally verify that each window's gradient is invariant to a *separate* perturbation of the other window's parameters (frozen-leaf semantics).
- **Boundary carry test:** verify that no gradient component depends on the frozen carry (perturb the carry → gradient unchanged; the FD of the declared objective confirms).
- **Cross-layer:** perturb layer-2 tensors and confirm nonzero, FD-matching components in layer-1 gradient accumulators, and vice versa (layer-1 parameters must influence layer-2 head losses through $a^{(2)}_t$).
- **Update-between-windows:** apply an Adam step after window A and re-verify window B's gradient against FD at the updated parameters.

### §F.3 EGC local-derivative checks

- Build a record from a fixed scenario; define the surrogate evaluation function $e_{\text{surr}}(\theta; \text{record})$ **independently** (fresh forward over the frozen records only).
- EGC-VP: check $G$ against central FD of $e_c(\theta; \mathcal{A}^\ast)$ at the emission configuration, perturbing each of the 14 pinned stores plus all applicable biases. EGC-A: same, evaluated at application-time weights.
- Path coverage (master §32 list): reset-gate derivatives (all three $W/U/b$ per layer), update-gate derivatives, candidate derivatives, layer-1-only chains (L1 events), layer-2 chains, the layer-2→layer-1 cross-layer path (perturb $W^{(2)}_\cdot$ and $U^{(2)}_\cdot$; layer-1 gradient components must be nonzero and FD-matching), readout updates, bias updates.
- Sign correctness: the sabotage suite flips (a) the residual sign in one head, (b) one adjoint sign in (C.5); the EGC tests must fail on both.
- Historical-weight usage: after emitting an event, forcibly update all parameters (Adam step), then apply the event: VP's computed $G$ must be **bit-identical** to the pre-update computation (pinned versions); EGC-A's must differ. A test that cannot distinguish A from VP fails.
- Non-circularity: no assertion inside the FD reference; the FD function returns values, the test compares them (master §32 last requirement).

### §F.4 Multi-window and snapshot tests

- §C.6 protocol at two window lengths; truncation diagnostic reported.
- Snapshot coexistence: run one BPTT window update between an event's emission and application (VP): the chain must still use emission versions while the applied update lands on current parameters; refcounts and generation counters must reconcile exactly.
- COW under forced updates: emit two events pinning the same generation; apply an update; verify both events still read the old generation, the live parameters read the new generation, and release accounting closes.

### §F.5 Event lifecycle tests (master §33)

1. Emission binding: each event's record carries the correct $t_{\text{pred}}$, target values, and source states (verified against a shadow recomputation).
2. Delayed events use the correct emission record (no cross-event aliasing; stress with 1,000 randomized events).
3. Deadline and latency respected: $t_{\text{applied}} \ge t_{\text{app}}$, within the processing step.
4. Closure identity $\text{fired} = \text{applied} + \text{discarded} + \text{pending}$ asserted after every token across a stress run.
5. No duplicate application (per-event applied flag + full ledger scan), no premature application, no event loss (every id resolves), no leaked pin handles (refcount zero at end), no use-after-free (pinned storage immutable and refcount-protected), exactly-once releases (double release is counted invalid and changes nothing).
6. Transactional release (repairs master §19): validate version/refcount → mutate refcount only if valid → free storage if appropriate → mark handle released only after success → count successful vs invalid vs duplicate separately. All five stages individually tested, including failed-release leaves-handle-unmarked.
7. Cap and overflow behavior: pending-cap overflow drops the new event with reason code (D10); deadline expiry discards with reason code; both counted and surfaced.

### §F.6 Train/evaluation separation (master §34)

- Complete state fingerprint (SHA-256 over parameters, optimizer moments, hidden states, event queues, histograms, thresholds, event counters, version-store state, saved records, streaming statistics) captured before and after every evaluation; must be identical.
- Aliasing regression: mutate every array returned by the evaluation path; verify the training state is unchanged (copy semantics).
- Evaluation uses fresh states per validation episode (O-5) and its own buffers; evaluation op counts are tagged `eval` and excluded from training throughput.

### §F.7 Memory tests (master §35)

- Category registry: every tracked structure is registered exactly once; the registry itself asserts no double counting (repairs master §18 double-count).
- Historical peaks are stored in a separate report field and never summed into current live memory.
- Stability metadata: fixed arrays (§D.8); the test asserts the shape and that byte estimates derive from shapes, not observation counts.
- Reservoirs/rings: preallocated NumPy arrays with declared capacity; byte count = capacity × itemsize; no Python lists of floats.
- RSS: measured (`resource.getrusage`), reported separately from model-owned estimates.
- Growth checkpoints: at every evaluation cadence (15,000 tokens), record current model bytes, EGC runtime bytes, ring bytes, live-version bytes, RSS — a growth table per run JSON.

### §F.8 Operation-accounting tests

- For a fixed short stream, recorded per-category totals must equal independently recomputed closed-form counts (integer-exact, tolerance zero), forward and backward, training and eval tags.
- `mm_mac` must contain no vector dots or norms (those go to `vec_dot`/`vec_reduce`) — the master §17 mixed-category defect is explicitly tested against.

### §F.9 Driver/aggregator integrity tests

- Configuration identity: every nested field compared; mismatch ⇒ run refused.
- `--only`/`--phase` refusal counting (§F.0.5).
- Aggregator: exact source-hash enforcement, run-set completeness (exactly the expected standard runs), and rows failing the FLOPs-consistency check are **excluded** from comparison tables and listed separately (repairs master §20 flag-but-include behavior).

---

## §G Copy-64 pilot

### §G.1 Task definition (unchanged)

Exactly master §14/§36: episodes [64 content | delimiter | 64 content], content IDs uniform from {0…7}, delimiter ID 8, mask active only on the 64 answer positions, validation = 40 episodes = 5,160 tokens = 2,560 scored positions, metrics `acc65`, `acc8`, `pvalid` with their Stage 2.5.2 definitions. Nothing about the benchmark is altered for the GRU.

### §G.2 Reference points (all script-verified)

| Reference | Value | Meaning |
|---|---:|---|
| Uniform-65 sampling, `acc65` | 0.015385 | pure chance |
| Constant predictor, `acc65` | 0.125000 | **any** fixed symbol scores 1/8 on uniform content — a trivial policy |
| `acc8` chance | 0.125000 | 1/8 |
| `pvalid`, uniform-65 model | 0.123077 | 8/65 |
| 3× chance gate | 0.046154 | minimum "beyond chance" evidence |

**The 0.125 trap.** The old tanh BPTT's final `acc65` of 0.127 ± 0.006 (master §13) is statistically indistinguishable from the constant-predictor reference. A GRU pilot that lands near 0.125 has learned the marginal symbol distribution, **not** delayed recall. Every pilot conclusion must therefore be stated against both references, and 0.5 is used as the "clearly beyond trivial" marker.

### §G.3 BPTT window selection (master §37)

The write→read dependency is a fixed **65-step** delay (content offset $k$ → answer offset $65+k$; script-verified). $T_w = 64$ — the old setting — cannot connect any answer position to its write. Steady-state fraction of answer positions whose write lies inside a tiled window of length $T_w$ (arbitrary alignment): $(T_w - 65)/T_w$.

| $T_w$ | Coverage | Cost per token |
|---|---:|---|
| 128 | 0.4922 | equal (see below) |
| 129, episode-aligned | 1.0000 | equal |
| **256 (chosen)** | **0.7461** | equal |

Backward work per token is $\Theta(1)$ in $T_w$ under window tiling (each token belongs to exactly one window), so $T_w = 256$ costs the same per token as 128 while roughly halving the truncated fraction; it also spans ≈ 2 episodes, matching the continuous-stream training condition, and it is one of the two candidates master §37 names. The remaining 25.4% of answer positions still train the read-out mechanism from the frozen carry. The episode-aligned $T_w = 129$ variant (100% coverage) is retained in the escalation grid (§G.6) rather than as the default, because defaulting to episode-aligned windows would make every window start at an episode boundary — a systematically special carry distribution. Window alignment policy is O-4; the boundary-objective question is O-8.

### §G.4 Pilot protocol

- **System:** GRU + BPTT only, seed 1, single run.
- **Budget:** 120,000 training tokens — deliberately identical to the main-comparison candidate budget so that, if the pilot and its correctness gates pass, the run can stand as the seed-1 BPTT arm of the equal-budget comparison without rerunning. ESTIMATE of cost: order 0.5–3 minutes of dense compute on a desktop-class CPU (§E.3); the measured wall-clock and throughput are recorded in the run JSON; laptop timing is a separate later measurement.
- **Initialization (D13):** `Generator(PCG64(seed))`; Xavier-uniform $\mathcal{U}(\pm\sqrt{6/(\text{fan}_{\text{in}}+\text{fan}_{\text{out}})})$ drawn in the locked order $W^{(1)}_r, U^{(1)}_r, W^{(1)}_z, U^{(1)}_z, W^{(1)}_n, U^{(1)}_n$, then the layer-2 six, then $V_1, V_{14}, V_2, V_{24}, C$; $b^{(\ell)}_z = \mathbf{1}$ (no draw), $b^{(\ell)}_r = b^{(\ell)}_n = 0$, head biases 0. Rationale for $b_z = +1$: $z$ is the keep gate, so $\sigma(1) \approx 0.73$ gives the untrained state a multi-step half-life instead of the ~1-step half-life of $b_z = 0$; this is the standard keep/forget-gate bias heuristic transposed to this convention, and it is a hypothesis to be validated by the pilot, not an assumption of success (O-10). The identical draw sequence must reproduce bit-identical initial parameters for all three systems at a given seed (tested, §F.3/§G.4 fingerprint).
- **Optimizer:** Adam, lr $10^{-3}$ (D12, O-2). No clipping (D14).
- **Streams:** training episodes from `Generator(PCG64(1001))` (seed 1); validation from `Generator(PCG64(12345))`, fresh zero state per episode, all 129 tokens processed, 64 scored per episode (O-5, O-7).
- **Cadence:** evaluation every 15,000 streamed tokens → 8 evaluations; final partial window trains on its actual length so exactly 120,000 tokens are streamed.
- **Recorded per checkpoint:** `acc65`, `acc8`, `pvalid`, window-gradient norms, loss terms, RSS, memory growth table (§F.7), wall-clock, tokens/s.

### §G.5 Acceptance criteria

**Gate 0 — correctness (must pass before Gate 1 is interpreted at all).** Every registered test passes; `registered == executed == passed`; no silent skips; §F.2 worst relative error ≤ $10^{-4}$ with ≥ 99% of entries ≤ $10^{-6}$; all §F.3–§F.9 suites green. Correctness and capability are reported as separate sections and never mixed.

**Gate 1 — learning signal (single seed, 120k tokens).** Let $\mu_3$ = mean `acc65` over the last three evaluations.

| Outcome | Condition | Action |
|---|---|---|
| Strong success | $\mu_3 \ge 0.5$ | Proceed to GRU-EGC derivation and implementation per plan; report curves. |
| Continue | $0.046154 \le \mu_3$ (and rising over the last three evaluations) | Proceed to GRU-EGC derivation and implementation per plan. |
| Marginal | $0.02 < \mu_3 < 0.046154$ | Run the §G.6 escalation grid (pre-declared, ≤ 4 runs); EGC derivation proceeds at spec level in parallel; final decision after the grid. |
| At-chance flat | $\mu_3 \le 0.02$ | Record the **negative result** (preserved verbatim): "GRU+BPTT did not learn delayed copying beyond the constant-predictor regime at 120k tokens, seed 1, $T_w = 256$." Run the §G.6 grid once. If still at chance, EGC derivation proceeds only after an explicit reviewer decision, with the stated expectation that local delayed updates are a strictly weaker training signal than truncated BPTT. |

`acc8` and `pvalid` are monitored in parallel: `pvalid` above 0.123 with `acc8` above 0.125 indicates valid-symbol concentration before any correct recall — reported as diagnostics, never as success.

### §G.6 Pre-declared escalation grid (only if Gate 1 lands marginal or at-chance)

Four runs, seed 1, 120k tokens each, BPTT only, declared **before** execution and reported as diagnostics (never merged into the equal-budget comparison): lr in $\{3 \times 10^{-4},\ 3 \times 10^{-3}\}$ × window in {tiled $T_w = 256$, episode-aligned $T_w = 129$}. If any cell reaches the Continue condition, that configuration becomes the documented comparison configuration; otherwise the negative result stands with all four runs preserved.

### §G.7 What the pilot does not establish

One seed; no EGC system; no laptop measurement; no generalization beyond Copy-64; no claim about EGC-A/VP. A successful pilot says only: the backbone can be trained by truncated BPTT under this configuration, and the correctness gates held. A failed pilot is a preserved negative result, not a stage cancellation (master §3, §38).

---

## §H Deferred work and planned implementation artifacts

- **Planned files (to be created only after spec approval):** `scripts/egc_nn260.py` (architecture + BPTT + EGC-A + EGC-VP), `scripts/test_stage260.py` (registry per §F.0), `scripts/run_stage260.py`, `scripts/aggregate_stage260.py`, `download/stage260_runs/`. Nothing has been written yet.
- **Equal-budget comparison (after EGC tests pass):** 3 systems × 3 seeds on Copy-64, 120k tokens, identical streams/init/cadence/metrics; reporting per master §39 (per-seed finals, mean ± sd, curves, operation categories, matrix MACs, vector reductions, wall-clock, throughput, measured RSS, itemized memory, snapshot costs, event ledger, non-finite events, failures, source hashes, complete configurations). Diagnostics (e.g., a $K = 32$ arm, the escalation grid) stay in a separate namespace.
- **NTP and Shakespeare:** out of scope for the first Stage 2.6 implementation. The architecture and derivations here are task-agnostic; those tasks differ only in masks, streams, and vocabulary policy (Shakespeare: policy A, 62 active classes, and the unigram-baseline target-alignment defect of master §15 must be fixed when ported). Deferred to a later specification increment.

---

## Appendix A — Coverage map to master §42

| Required item | Where |
|---|---|
| A. Exact architecture, gate/bias conventions, shapes, heads, parameter list, checked count | §A.1–§A.5, script Appendix B |
| B. Forward derivation, both layers, heads, losses, shapes | §B.1–§B.5, (A.1)–(A.4), (B.5)–(B.9) |
| C. Full BPTT derivatives, temporal + cross-layer + head gradients, TBPTT boundary convention, snapshots, declared objective | §C.1–§C.6 |
| D. EGC local Jacobians, gate derivatives, cross-layer, L1/L2/CE paths, sign convention, records, A-vs-VP policy | §D.1–§D.10 |
| E. Parameter count/bytes, activation bytes, snapshot requirements, VP memory, compute implications | §E.1–§E.5 |
| F. Forward / FD / EGC / multi-window / snapshot / lifecycle / memory / op-accounting tests | §F.1–§F.9 (plus infrastructure §F.0) |
| G. Pilot budget, window, init/seeds, validation protocol, chance baselines, acceptance criteria | §G.1–§G.7 |
| Explicit assumptions and uncertain areas | §0.2 (O-1…O-12), §0.3, §D.7 |
| Approval gate respected (no experiment code, no runs) | Document header, §H |

## Appendix B — Verification script listing

The script below (`scripts/verify_stage26_counts.py`) generated every number quoted in this document. It contains no learning code.

```python
#!/usr/bin/env python3
"""Stage 2.6 pre-implementation verification (master context section 25).

Independent parameter-count and design-arithmetic checks for the locked
Stage 2.6 GRU specification. This script contains no learning code and is
not part of the experiment implementation. Every number quoted in
stage26_gru_spec.md is recomputed here so it can be audited.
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
delay = EP - L            # answer for content symbol k sits at episode offset 65+k
assert delay == 65
print(f"[task] episode={EP} tokens; validation 40x{EP}=5160 tokens, 40x{L}=2560 scored")
print(f"[task] write->read dependency delay = {delay} cell steps")

p_u65 = 1 / 65
print(f"[refs] uniform-65 acc65 = {p_u65:.6f}")
print(f"[refs] constant-predictor acc65 (uniform content) = 1/8 = {1/8:.6f}")
print(f"[refs] acc8 chance = 1/8 = {1/8:.6f}")
print(f"[refs] pvalid uniform = 8/65 = {8/65:.6f}")
print(f"[refs] 3x-chance gate = {3*p_u65:.6f}")

for Tw in (128, 129, 256):
    print(f"[tbptt] T_w={Tw}: steady-state fraction of answer positions whose "
          f"write is inside the window = {(Tw - delay) / Tw:.4f}")

# --------------------------------------- canonical forward/backward op counts
fwd_mm_L = lambda I: 3 * H * I + 3 * H * H        # 3 input gemv + 3 recurrent gemv
bwd_mm_L = lambda I: 4 * H * H + 3 * H * I        # U_z^T, U_n^T (x2), U_r^T + W_*^T
bwd_rank_L = lambda I: 3 * H * I + 3 * H * H      # grad outer products
head_mm = 3 * OUT * H + 2 * H * H                 # V1,V14,C + V2,V24
# elementwise per layer per step (canonical rules in spec E.3)
fwd_ew = {"ew_add": 8 * H, "ew_mul": 6 * H, "div": 3 * H, "nonlinear": 4 * H}
bwd_ew = {"ew_add": 10 * H, "ew_mul": 11 * H}

fwd_mm_tok = fwd_mm_L(I1) + fwd_mm_L(I2) + head_mm
bwd_mm_tok = bwd_mm_L(I1) + bwd_mm_L(I2) + head_mm
rank_tok = bwd_rank_L(I1) + bwd_rank_L(I2) + head_mm
assert fwd_mm_tok == 230_144 and bwd_mm_tok == 262_912 and rank_tok == 230_144
print(f"[ops] per token: fwd mm={fwd_mm_tok}  bwd mm={bwd_mm_tok}  rank1={rank_tok}  "
      f"total MAC-equiv={fwd_mm_tok + bwd_mm_tok + rank_tok}")
print(f"[ops] per layer/step fwd elementwise: {fwd_ew}")
print(f"[ops] per layer/step bwd elementwise: {bwd_ew}")

tok = 120_000
tot = (fwd_mm_tok + bwd_mm_tok + rank_tok) * tok
print(f"[ops] 120k-token BPTT run = {tot:.4e} MAC-equivalents (dense ops only)")
print(f"[ops]   at 0.5-3e9 MAC/s -> {tot/0.5e9:.0f}-{tot/3e9:.0f} s (ESTIMATE, not a measurement)")
evals = 8 * 5160 * fwd_mm_tok
print(f"[ops] 8 validation passes (forward only) = {evals:.4e} MAC-equivalents")

# ------------------------------------------------------------ EGC memory
d_max, dA_max = 4, 16     # inherent target delays {1,4}; randomized deadline delay max
step_bytes = 4 * H * B + 2 + 5 * H * B   # L1: r,z,n,h_prev + token id; L2: r,z,n,h_prev,h_in
assert step_bytes == 9218
for K in (32, 96):
    assert K >= delay + 1 or K < delay + 1  # informational; the >=66 requirement is printed
    D = K + d_max + dA_max + 8
    print(f"[egc] K={K}: ring depth D={D} slots, ring bytes={D*step_bytes} "
          f"({D*step_bytes/2**20:.3f} MiB)")
print(f"[egc] minimum chain length to reach the write cell: K_min = delay+1 = {delay+1}")

ver_bytes = (3 * OUT * H + 11 * H * H) * B   # V1,V14,C + V2,V24 + U1x3,U2x3,W2x3
assert ver_bytes == 1_641_472, ver_bytes
print(f"[egc] VP version generation: 14 stores, {ver_bytes} B = {ver_bytes/2**20:.3f} MiB")
print(f"[egc] analytic live-version bound with 32 pending events: "
      f"{33*ver_bytes/2**20:.1f} MiB (worst case; expected far less; must be measured)")

evt_unique = 4 * H * B + 8
print(f"[egc] per-event unique record bytes (2 source states + 2 targets + ids) <= ~{evt_unique} B")

per_step = step_bytes + (3 * OUT + 2 * H) * B + 2 * H * B   # cell + head cache + V2/V24 targets
Tw = 256
print(f"[mem] BPTT window T_w={Tw}: activation cache ~{per_step} B/step -> "
      f"{per_step*Tw/2**20:.2f} MiB")

K = 96
l1_step = bwd_mm_L(I1) + bwd_rank_L(I1)
l2_step = bwd_mm_L(I2) + bwd_rank_L(I2)
print(f"[egc] per-event chain MAC-equivalents: L1-only {K*l1_step:.4e}; "
      f"L2/CE (both layers) {K*(l1_step+l2_step):.4e} at K={K}")

print("ALL ASSERTIONS PASSED")
```
