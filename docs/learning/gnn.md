# Graph surrogate: learning on the parts-assembly graph

Code: `src/rover_sim/ml/gnn.py` · experiment: `scripts/ml/gnn_vs_mlp.py` · results:
`runs/summaries/gnn_vs_mlp.json`, `runs/summaries/gnn_vs_mlp.png`

## Why a graph

The MLP surrogate sees a design as one one-hot block per slot. It learns "part
`wheel_syn0_007` is good". It never learns *why*: a 0.5 m wheel with good grip. A
part it has never seen becomes a column of weights that never trained, so it
can't reason about new hardware. A rover is also an assembly. Parts connect
through mounts and a power bus, and much of the physics runs along those links.
Wheel size matters through the suspension's wheel count and the motor's torque.
Heater draw matters through the battery. A graph neural network (GNN) works on
that structure directly.

## The model

- **Nodes:** one per slot (10). Each node's features are that part's numeric
  fields from `synthetic.NUMERIC_FIELDS`, mapped by `log1p(x / median)` and
  z-scored using catalog statistics. Discrete flags are added (wheel count,
  suspension kind, RTG vs solar, rechargeable), plus the knob that acts on that
  part (array tilt on `power`, drive-speed fraction on `motor`). Everything is
  padded to a common width. A learned slot-type embedding is added on top.
- **Edges** (undirected, two types):
  - *Mechanical:* chassis to suspension, battery, power, mast, arm, heater and
    comms; suspension to wheel; wheel to motor.
  - *Electrical bus:* battery to power, motor, heater, comms, mast, arm and
    chassis (avionics).
- **Mission:** `mission_features` is embedded once and added to every node and
  to the readout. This is graph-level conditioning, not an extra node.
- **Message passing:** 3 layers. Each layer computes
  `m_ij = MLP([h_i, h_j, edge_type])`, averages the messages into each receiver
  with `index_add_` (block-diagonal batching by offsetting node indices), then
  updates nodes with a GRU cell and LayerNorm.
- **Readout:** `[mean, max, mission]` feeds an MLP, then the same heads as the
  MLP ensemble: score (sigmoid), 3 margins and mode logits.
- **Ensemble:** 5 bootstrap members. Their spread is the uncertainty, returned
  as the same `Prediction` type.
- **API:** `GraphEnsemble.fit(dataset, cfg, cat)` and
  `.predict_designs(designs, mission, cat=...)`. Pass a larger catalog to score
  parts that were never in training.

## The experiment

Setup:

- 30% of the synthetic part ids in every slot are held out (45 parts).
- Training uses 2000 designs drawn only from the remaining parts.
- The test set is 500 designs, each containing at least one held-out part.
- Both models are also run on a normal random 2000/500 split of the full catalog.

Score MAE (train-mean baseline is about 0.37–0.41):

| mission | split | MLP MAE | GNN MAE | MLP mode acc | GNN mode acc | MLP 2σ cov | GNN 2σ cov |
|---|---|---|---|---|---|---|---|
| rocky | unseen parts | 0.184 | **0.073** | 0.73 | **0.89** | 0.54 | 0.80 |
| rocky | random | 0.117 | **0.076** | 0.85 | **0.90** | 0.73 | 0.81 |
| jezero delta | unseen parts | 0.162 | **0.072** | 0.77 | **0.88** | 0.66 | 0.71 |
| jezero delta | random | 0.129 | **0.073** | 0.81 | **0.91** | 0.75 | 0.77 |

What it shows:

- **The GNN barely notices new parts.** Its MAE on unseen parts (0.072–0.073)
  matches its random-split MAE.
- **The MLP gets 40–55% worse on unseen parts, and worse still as a design
  carries more of them.** On rocky its MAE rises from 0.15 with one held-out
  part to about 0.21 with three. The GNN stays at 0.06–0.10 throughout.
- **The GNN also wins on the ordinary random split.** Describing parts by their
  attributes shares statistics across similar parts, so it uses the data more
  efficiently.

## Limits

- **Easy held-out parts.** The held-out parts are synthetic interpolations
  between real parts, so they sit *inside* the feature envelope the GNN trained
  on. This tests interpolation to new ids, not extrapolation to new kinds of
  hardware. A part well outside the catalog's ranges would be a harder test.
- **Uncertainty is too narrow.** Neither ensemble is calibrated. 2σ coverage is
  0.54–0.81, short of 0.95. The GNN is closer, but its spread is also smaller.
  Bootstrap disagreement says nothing about how novel the inputs are.
- **Hand-written graph.** The edge list encodes engineering judgment. A wrong or
  missing interface is a modelling bias, though 3 hops still cover the whole
  10-node graph.
- **Cost.** One GNN fit takes about 2–3 minutes on CPU, against 20–60 s for the
  MLP (fit times are in the JSON). It is about 5× slower to fit and slower to
  query. That matters inside BO loops that refit often.
- **One run.** These numbers come from a single seed and a single hold-out draw.
  The gaps are large compared with likely noise, but no confidence intervals
  were computed.
