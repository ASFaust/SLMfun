# SystematicRNNExploration: Summary

A grid search over gated RNN cell variants for **byte-level language modelling on enwik8**, trained **fully online without backpropagation through time**. This file summarises what was built, what was run, and what the result JSONs actually say. The numbers below were recomputed from `results_01_all/`, `results_02_big/` and `results_03/`. They are not copied from `readme.md`, which was written after stage 1 and is partly outdated.

---

## 1. Training setup (shared by all stages)

| | |
|---|---|
| Data | `enwik8`, raw bytes, one-hot (256) |
| Streams | 256 parallel streams (batch), each a random 1000-byte window |
| Update rule | **one Adam step per byte** (lr 1e-3), loss = CE of the next byte |
| Recurrence | `self.state = new_state.detach()` after every step, so **gradient horizon = 1 step** |
| Reset | state zeroed after every 1000-byte window |
| Steps | 10k (stage 1, 3) or 50k (stage 2). 10k steps = only 10 windows ≈ 2.6M bytes seen |
| Logged metric | EMA(0.95) of the per-step loss, in **nats/byte** |

The model is `input_embedding (256→S) → n_layers × RNNLayer(S) → output_embedding (S→256)`.

**Metric note.** The scripts rank runs by `min loss`, the minimum of a noisy EMA, which is optimistically biased. In this file **"final" = the mean of the last 10 logged EMA values**, which is more honest. `min loss` is usually about 0.05–0.09 lower. As a rough guide: a unigram model sits around 3.5. Runs below ~1.9 are clearly using memory beyond the last byte (the readme's threshold). 1.48 nats ≈ 2.14 bits/byte.

---

## 2. The architecture space

One `RNNLayer` (see [RNNLayer.py](RNNLayer.py)) with 7 boolean switches:

```python
comb = [x, s_old]
if input_gate:  x, s_old = σ(Wx·comb)*x, σ(Ws·comb)*s_old ; comb = [x, s_old]
cand = tanh(W·comb)                                    # new_state candidate
if state_gate:  g = σ(Wg·[comb,cand]);  cand = g*cand + (1-g)*s_old   # GRU-like interpolation
if forget_gate: f = σ(Wf·[comb,cand]);  cand = f*cand                 # multiplicative damping of the whole new state
out_in = [cand if new_state] + [s_old if old_state] + [x if residual]
y = Wo·out_in
y = y*σ(Wog·[y,out_in]) if output_gate else swish(y)
s = cand.detach()
```

Two things about the naming:
- The **"forget gate"** is not the LSTM forget gate. It scales the *new* state after the update and has no additive path. Combined with the state gate it acts as `s_new = f·(g·cand + (1−g)·s_old)`.
- **"residual"** is not an additive skip. It concatenates the layer input `x` into the readout, so the input can bypass the state.

Grid: 2⁷ flag combinations minus the invalid ones (neither new nor old state) = 96 cells, × `n_layers ∈ {1,2,3}` × `state_size ∈ {32, 256}`. 32-wide states were only run with residual. **432 configs in total.**

---

## 3. The three stages

| Stage | Script | Runs | What |
|---|---|---|---|
| 1 | `training_01_all.py` | 432 × 1 seed, 10k steps | full grid |
| 2 | `training_02_big.py` | 156 × 1 seed, 50k steps | top 10% of stage 1, plus 512-wide and/or 3-layer variants |
| 3 | `training_03.py` | top 10 of stage 2 × 10 seeds, 10k steps | seed variance check (99/100 finished) |

### Stage 1: full grid (432 runs, 10k steps)

Median final loss 2.09. 42% of runs reach `min loss` < 1.9. 23 runs **diverged/died** (stuck at the unigram level, ~3.5).

**Paired effect of each switch** (flip one flag with everything else fixed; Δ = with − without; negative = helps):

| Switch | mean Δ | median Δ | "with" is better in |
|---|---|---|---|
| **use_new_state** | **−0.45** | **−0.28** | **97%** of pairs |
| **use_residual** | **−0.42** | **−0.16** | **76%** |
| state_size 32 → 256 | −0.49 (mean over matched configs) | | |
| use_output_gate | −0.07 | −0.03 | 66% |
| use_input_gate | −0.14 | +0.00 | 48% |
| use_forget_gate | −0.04 | +0.01 | 46% |
| use_state_gate | +0.00 | −0.01 | 57% |
| use_old_state | +0.02 | +0.01 | 42% |

Depth at 256 wide (mean final loss):

| n_layers | no residual | residual | dead runs (no residual) |
|---|---|---|---|
| 1 | 2.01 | 1.87 | 0 |
| 2 | 2.23 | 1.82 | 9 |
| 3 | 2.51 | 1.81 | 14 |

**All 23 dead runs are non-residual stacks with ≥2 layers**, and 22 of them have no input gate. Most of the input gate's large *mean* benefit comes from rescuing these deep stacks. Its median effect is zero.

Best stage-1 runs (final ≈ 1.64–1.66) are 256-wide, residual, and almost all use the forget gate.

### Stage 2: longer and wider (156 runs, 50k steps)

| | mean final loss |
|---|---|
| same config, 10k → 50k steps | **−0.11** (median −0.08) |
| same architecture, 256 → 512 wide | −0.02 (median −0.03) |
| forget gate: with vs without | 1.62 vs 1.81 |
| input gate: with vs without | 1.61 vs 1.68 |
| residual: with vs without | 1.61 vs 1.71 |
| old_state: with vs without | 1.68 vs 1.60 |
| layers 1 / 2 / 3 | 1.61 / 1.60 / 1.68 |

The **top 12 runs all use input + forget + state gate and are 512 wide** (one 256-wide run comes 13th). Best single run: 2 layers, 512 wide, all four gates, residual, no old state, final **1.485** (min 1.408). The worst runs are again deep non-residual stacks without an input gate.

### Stage 3: seed variance (10 seeds × top 10 configs, 10k steps)

| # | layers | S | in | fgt | out | state | old | res | final mean ± std (min–max) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 512 | ✓ | ✓ | ✓ | ✓ | – | – | **1.615 ± 0.019** (1.593–1.660) |
| 2 | 2 | 512 | ✓ | ✓ | – | ✓ | – | ✓ | 1.628 ± 0.019 |
| 3 | 2 | 512 | ✓ | ✓ | – | ✓ | ✓ | ✓ | 1.630 ± 0.017 |
| 4 | 3 | 512 | ✓ | ✓ | – | ✓ | ✓ | ✓ | 1.638 ± 0.015 |
| 5 | 2 | 512 | ✓ | ✓ | ✓ | ✓ | – | ✓ | 1.640 ± 0.015 (stage-2 winner) |
| 6 | 2 | 512 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 1.641 ± 0.018 |
| 7 | 3 | 512 | ✓ | ✓ | ✓ | ✓ | – | ✓ | 1.656 ± 0.021 |
| 8/9 | 3 | 512 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 1.663 / 1.670 (same config listed twice) |
| 10 | 3 | 512 | ✓ | ✓ | – | ✓ | – | – | 1.701 ± 0.019 |

Seed noise (σ ≈ 0.015–0.02) is about as large as the gaps between the top 6 configs, so **these are statistically about equal**. The stage-2 winner drops to 5th, which shows its 1.485 was partly a lucky seed. The one difference that holds up is depth: 3 layers are consistently a little worse, and 3 layers without residual are clearly worse.

---

## 4. What actually matters for a streaming RNN without BPTT

Ranked by effect size:

1. **The recurrent weights must get *any* gradient (`use_new_state`). This is the biggest effect.**
   This switch looks like an output-wiring detail but it is more than that. Because the state is detached, with `use_new_state=False` the readout only sees `s_old`, so `state_nn`, the state gate and the forget gate get **no gradient at all**. The recurrence is a fixed random projection, which makes the model an *echo-state network / reservoir* with a trained readout. Such models top out at 1.80. Routing `new_state` into the current output gives the recurrence a **1-step truncated-BPTT signal**: it learns to turn (x_t, s_{t−1}) into something that predicts x_{t+1}. That alone beats the reservoir in 97% of matched pairs. Feeding *both* old and new state to the readout adds nothing and slightly hurts.

2. **State width.** 32 → 256 is huge: no 32-wide run gets below 2.17, which is close to "no memory". 256 → 512 gives a smaller but consistent ~0.02–0.03. Every top configuration in stages 2–3 is 512 wide.

3. **Training length / data seen.** 10k → 50k steps gives ~0.1 nats, more than any gate choice. At 10k steps the models have seen only 10 windows per stream, so all stage-1 and stage-3 rankings are early-training rankings.

4. **Trainability of the stack: residual path, or an input gate, for depth > 1.** Without the `x` bypass, deep stacks often die: 23/432 runs collapsed, all non-residual and ≥2 layers. Even when they survive they are worse. With residual, depth is roughly neutral.

5. **Depth itself does not help.** 1 ≈ 2 > 3 layers in every stage. Without BPTT each layer's state is trained only through a 1-step signal from the layers above, so extra layers add optimisation difficulty without adding usable memory.

6. **Gates: small effects that only show up with longer training.** At 10k steps on the full grid, the gate switches have near-zero median effects. Once training is longer and wider (stage 2), the **input + forget + state gate combination** clearly dominates: the top 12 runs all have it, and the forget gate in particular is worth ~0.1–0.2 nats there. A plausible reading: in a 1-step-gradient regime, multiplicative gates are the only way the cell can learn to *keep* or *wipe* state contents, which it cannot learn through credit assignment over time. The output gate (versus plain swish) is neutral.

7. **Old state in the readout (`use_old_state`): neutral to slightly harmful.** Drop it.

### Recommended default from this study
1–2 layers, state size ≥ 512, input + forget + state gates, `use_new_state=True`, `use_old_state=False`, residual on (required if more than 1 layer), output gate optional. Then train as long as possible: that matters more than the remaining cell details.

---

## 5. Corrections to `readme.md`

- The readme says input and output gates are *not* beneficial. That was based on the single best stage-1 run. Across stages 2–3, **every top configuration uses the input gate**, and the output gate is neutral.
- The readme says the state gate is not very useful. At 10k steps on the full grid that holds (Δ ≈ 0). In stages 2–3 every top config has it, but it was never ablated in isolation there.
- "2 layers beat 3 layers" holds. In stage 3, the single-layer, all-gates, non-residual 512-wide cell is nominally the best.

## 6. Caveats

- **Single seeds in stages 1–2.** Stage 3 shows the seed σ is ≈ 0.02, so stage-1 differences smaller than ~0.05 are noise.
- **Training loss only.** There is no held-out evaluation, although with ~2.6–13M bytes seen out of 100M, overfitting is unlikely.
- **Parameter count is not controlled.** Each gate adds a full linear layer, so gated variants are also bigger.
- **The noisy EMA `min loss` was used for selection** between stages, which adds selection noise (winner's curse, as the stage-2 winner's drop shows).
- Stage 3 was run at 10k steps. The commit log notes that a 50k-step rerun was planned but never done.
- Stage 2 is seeded from the stage-1 top 10%, so its gate statistics are conditional on already-good configs. For example, only 24/156 stage-2 runs lack the forget gate.
