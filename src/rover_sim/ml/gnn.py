"""Graph neural-network surrogate over the parts-assembly graph (pure PyTorch).

The MLP surrogate (`surrogate.Ensemble`) sees a design as a one-hot vector of
part ids, so a part it never trained on is a column of untrained weights. Here
a design is a small graph instead:

* one node per slot (13 nodes since catalog v2, `parts.SLOTS` order);
* node features = that part's numeric attributes (log-scaled, z-normalised from
  catalog statistics, padded to a common width) + a few discrete flags + the
  knob that acts on that part (array tilt on `power`, drive-speed fraction on
  `motor`); a learned slot-type embedding is added on top;
* edges = physical interfaces, two types (see `EDGES`): mechanical mounts and
  the electrical bus;
* the mission enters as graph-level conditioning: `dataset.mission_features`
  is embedded once and added to every node and to the readout.

Message passing (3 layers): m_ij = MLP([h_i, h_j, edge_type]); mean-aggregate
into each receiver with `index_add_`; GRU-cell node update. Readout =
[mean_nodes, max_nodes, mission] -> MLP -> the same three heads as the MLP
ensemble (score sigmoid, 3 margins, mode logits). Five bootstrap members; their
disagreement is the uncertainty, returned as the same `Prediction` type.

Because a part is described by what it *is* (mass, diameter, torque ...) rather
than which id it has, the model can be asked about a part it never saw.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from rover_sim.catalog.design import KNOBS, Design
from rover_sim.catalog.mission import Mission, load_mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.catalog.synthetic import NUMERIC_FIELDS
from rover_sim.ml.dataset import Dataset, mission_features
from rover_sim.ml.device import torch_device
from rover_sim.ml.surrogate import N_MODES, Prediction

N_NODES = len(SLOTS)
SLOT_INDEX = {s: i for i, s in enumerate(SLOTS)}

# Discrete attributes, encoded as extra columns: (field, transform).
DISCRETE: dict[str, tuple[tuple[str, Callable[[object], float]], ...]] = {
    "suspension": (("wheel_count", lambda v: float(v) / 6.0), ("kind", lambda v: float(v == "rocker_bogie"))),
    "power": (("kind", lambda v: float(v == "rtg")),),
    "battery": (("rechargeable", lambda v: float(bool(v))),),
    # phase 10 (catalog v2)
    "navigation": (("kind", lambda v: {"blind": 0.0, "teleop": 0.33, "stereo": 0.67, "lidar": 1.0}[v]),),
    "steering": (("kind", lambda v: {"skid": 0.0, "ackermann": 0.5, "explicit": 1.0}[v]),),
}
N_ATTR = max(len(NUMERIC_FIELDS[s]) + len(DISCRETE.get(s, ())) for s in SLOTS)
# Knob carried by a node: slot -> knob name.
NODE_KNOB = {"power": "array_tilt_deg", "motor": "drive_speed_frac"}
D_NODE = N_ATTR + 1  # attributes + knob column

MECH, ELEC = 0, 1
# Physical interfaces (undirected; both directions are added).
EDGES: tuple[tuple[str, str, int], ...] = (
    # mechanical: everything body-mounted bolts to the chassis
    ("chassis", "suspension", MECH),
    ("chassis", "battery", MECH),
    ("chassis", "power", MECH),
    ("chassis", "mast", MECH),
    ("chassis", "arm", MECH),
    ("chassis", "heater", MECH),
    ("chassis", "comms", MECH),
    ("suspension", "wheel", MECH),  # wheels hang off the rocker/bogie
    ("wheel", "motor", MECH),  # in-hub drive motor
    # electrical bus: the battery is the hub
    ("power", "battery", ELEC),
    ("motor", "battery", ELEC),
    ("heater", "battery", ELEC),
    ("comms", "battery", ELEC),
    ("mast", "battery", ELEC),
    ("arm", "battery", ELEC),
    ("chassis", "battery", ELEC),  # avionics load
    # phase 10 (catalog v2)
    ("chassis", "avionics", MECH),  # computer in the warm electronics box
    ("mast", "navigation", MECH),  # hazard / nav cameras on the mast
    ("suspension", "steering", MECH),  # corner steering actuators on the bogies
    ("steering", "wheel", MECH),
    ("avionics", "battery", ELEC),
    ("navigation", "avionics", ELEC),  # images -> computer (data + power)
    ("steering", "battery", ELEC),
)


def edge_template() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(src, dst, type) arrays for one graph, both directions."""
    src, dst, typ = [], [], []
    for a, b, t in EDGES:
        i, j = SLOT_INDEX[a], SLOT_INDEX[b]
        src += [i, j]
        dst += [j, i]
        typ += [t, t]
    return np.array(src), np.array(dst), np.array(typ)


# ---------------------------------------------------------------------------- features
class PartFeaturizer:
    """Turns parts into fixed-width, normalised vectors using catalog statistics.

    Every numeric field is mapped x -> log1p(x / median_positive) (sizes, masses,
    powers span orders of magnitude; zeros, e.g. rtg_power_w on a solar array,
    stay finite), then z-scored per slot over the catalog given at fit time.
    """

    def __init__(self, cat: Catalog):
        self.stats: dict[str, dict[str, tuple[float, float, float]]] = {}
        for s in SLOTS:
            st = {}
            for f in NUMERIC_FIELDS[s]:
                vals = np.array([float(getattr(p, f)) for p in cat.by_slot[s]])
                pos = vals[vals > 0]
                scale = float(np.median(pos)) if len(pos) else 1.0
                t = np.log1p(vals / scale)
                st[f] = (scale, float(t.mean()), float(t.std()) or 1.0)
            self.stats[s] = st

    def part_vector(self, part) -> np.ndarray:
        """Node feature vector of one part: normalised numeric attributes and flags."""
        s = part.slot
        v = np.zeros(N_ATTR, dtype=np.float32)
        k = 0
        for f in NUMERIC_FIELDS[s]:
            scale, mu, sd = self.stats[s][f]
            v[k] = (math.log1p(float(getattr(part, f)) / scale) - mu) / sd
            k += 1
        for f, fn in DISCRETE.get(s, ()):
            v[k] = fn(getattr(part, f))
            k += 1
        return v

    def design_nodes(self, designs: list[Design], cat: Catalog) -> np.ndarray:
        """(B, N_NODES, D_NODE) node-feature tensor."""
        cache: dict[str, np.ndarray] = {}
        knob = {k.name: k for k in KNOBS}
        out = np.zeros((len(designs), N_NODES, D_NODE), dtype=np.float32)
        for b, d in enumerate(designs):
            for s, i in SLOT_INDEX.items():
                pid = d.parts[s]
                if pid not in cache:
                    cache[pid] = self.part_vector(cat.get(pid))
                out[b, i, :N_ATTR] = cache[pid]
                if s in NODE_KNOB:
                    kn = knob[NODE_KNOB[s]]
                    out[b, i, N_ATTR] = (getattr(d, kn.name) - kn.lo) / (kn.hi - kn.lo)
        return out


# ---------------------------------------------------------------------------- model
@dataclass(frozen=True)
class GNNConfig:
    """Hyperparameters of the graph-network ensemble."""

    members: int = 5
    hidden: int = 64
    layers: int = 3
    epochs: int = 120
    batch: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-4
    seed: int = 0
    bootstrap: bool = True
    w_score: float = 4.0
    w_margins: float = 1.0
    w_mode: float = 0.3


def _mlp(d_in: int, d: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d), nn.SiLU(), nn.Linear(d, d_out))


class AssemblyGNN(nn.Module):
    """Message-passing network over the slot graph with score, margin and failure-mode heads."""

    def __init__(self, cfg: GNNConfig, n_mission: int = 12):
        super().__init__()
        d = cfg.hidden
        self.cfg = cfg
        self.node_in = _mlp(D_NODE, d, d)
        self.slot_emb = nn.Embedding(N_NODES, d)
        self.edge_emb = nn.Embedding(2, d)
        self.mission_in = _mlp(n_mission, d, d)
        self.msg = nn.ModuleList([_mlp(3 * d, d, d) for _ in range(cfg.layers)])
        self.upd = nn.ModuleList([nn.GRUCell(d, d) for _ in range(cfg.layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(cfg.layers)])
        self.readout = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        self.score = nn.Linear(d, 1)
        self.margins = nn.Linear(d, 3)
        self.mode = nn.Linear(d, N_MODES)
        src, dst, typ = edge_template()
        self.register_buffer("src", torch.tensor(src), persistent=False)
        self.register_buffer("dst", torch.tensor(dst), persistent=False)
        self.register_buffer("etype", torch.tensor(typ), persistent=False)
        deg = np.bincount(dst, minlength=N_NODES).astype(np.float32)
        self.register_buffer("inv_deg", torch.tensor(1.0 / deg), persistent=False)

    def forward(self, x: torch.Tensor, mf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B, N_NODES, D_NODE) node features; mf: (B, n_mission)."""
        B, N, _ = x.shape
        d = self.cfg.hidden
        g = self.mission_in(mf)  # (B, d)
        h = self.node_in(x) + self.slot_emb.weight[None] + g[:, None]
        h = h.reshape(B * N, d)
        # Block-diagonal batch: offset the per-graph edge template by N per graph.
        off = (torch.arange(B, device=x.device) * N)[:, None]
        src = (self.src[None] + off).reshape(-1)
        dst = (self.dst[None] + off).reshape(-1)
        e = self.edge_emb(self.etype).repeat(B, 1)
        inv_deg = self.inv_deg.repeat(B)[:, None]
        for msg, upd, norm in zip(self.msg, self.upd, self.norm):
            m = msg(torch.cat([h[src], h[dst], e], -1))
            agg = torch.zeros_like(h).index_add_(0, dst, m) * inv_deg  # mean aggregation
            h = norm(upd(agg, h))
        h = h.reshape(B, N, d)
        z = self.readout(torch.cat([h.mean(1), h.max(1).values, g], -1))
        return torch.sigmoid(self.score(z)).squeeze(-1), self.margins(z), self.mode(z)


# ---------------------------------------------------------------------------- ensemble
class GraphEnsemble:
    """Bootstrap ensemble of ``AssemblyGNN`` models with the same predict API as ``surrogate.Ensemble``."""

    def __init__(self, models: list[AssemblyGNN], cfg: GNNConfig, feat: PartFeaturizer, cat: Catalog, n_train: int = 0):
        self.models = models
        self.cfg = cfg
        self.feat = feat
        self.cat = cat
        self.n_train = n_train
        self.calibrator = None  # calibration.Calibrator, set by `calibrate`

    @staticmethod
    def _mission(dataset: Dataset, mission: Mission | None) -> Mission:
        return mission if mission is not None else load_mission(dataset.meta["mission"])

    @classmethod
    def fit(
        cls,
        data: Dataset,
        cfg: GNNConfig = GNNConfig(),
        cat: Catalog | None = None,
        mission: Mission | None = None,
        device=None,
        log=None,
    ) -> GraphEnsemble:
        """Train on `data` (designs + targets). Feature statistics come from `cat`."""
        if cat is None:
            raise ValueError("GraphEnsemble.fit needs the catalog the designs' parts come from")
        dev = device if device is not None else torch_device()
        mis = cls._mission(data, mission)
        feat = PartFeaturizer(cat)
        X = torch.tensor(feat.design_nodes(data.designs, cat), device=dev)
        MF = torch.tensor(np.tile(mission_features(mis), (len(data), 1)), dtype=torch.float32, device=dev)
        ys = torch.tensor(data.score, dtype=torch.float32, device=dev)
        ym = torch.tensor(data.margins, dtype=torch.float32, device=dev)
        yc = torch.tensor(data.mode, dtype=torch.long, device=dev)
        n = len(X)
        models = []
        for k in range(cfg.members):
            torch.manual_seed(cfg.seed * 1000 + k)
            rng = np.random.default_rng(cfg.seed * 1000 + k)
            idx = rng.integers(0, n, n) if cfg.bootstrap else np.arange(n)
            idx_t = torch.tensor(idx, device=dev)
            m = AssemblyGNN(cfg, MF.shape[1]).to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
            m.train()
            for ep in range(cfg.epochs):
                perm = idx_t[torch.tensor(rng.permutation(n), device=dev)]
                tot = 0.0
                for s in range(0, n, cfg.batch):
                    b = perm[s : s + cfg.batch]
                    ps, pm, pc = m(X[b], MF[b])
                    loss = (
                        cfg.w_score * nn.functional.mse_loss(ps, ys[b])
                        + cfg.w_margins * nn.functional.mse_loss(pm, ym[b])
                        + cfg.w_mode * nn.functional.cross_entropy(pc, yc[b])
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += float(loss.detach()) * len(b)
                sched.step()
                if log is not None:
                    log(k, ep, tot / n)
            m.eval()
            models.append(m.cpu())
        return cls(models, cfg, feat, cat, n)

    @torch.no_grad()
    def predict_designs(self, designs: list[Design], mission: Mission, cat: Catalog | None = None) -> Prediction:
        """Predict for designs; `cat` resolves part ids (defaults to the training catalog).
        Pass a larger catalog to score parts never seen in training."""
        c = cat if cat is not None else self.cat
        x = torch.tensor(self.feat.design_nodes(designs, c))
        mf = torch.tensor(np.tile(mission_features(mission), (len(designs), 1)), dtype=torch.float32)
        outs = [m(x, mf) for m in self.models]
        s = torch.stack([o[0] for o in outs]).numpy().astype(np.float64)
        mg = torch.stack([o[1] for o in outs]).numpy().mean(0)
        pr = torch.stack([torch.softmax(o[2], -1) for o in outs]).numpy().mean(0)
        p = Prediction(s.mean(0), s.std(0), mg, pr, s)
        return self.calibrator.apply(p) if self.calibrator is not None else p

    def calibrate(
        self,
        designs: list[Design],
        mission: Mission,
        y_score: np.ndarray,
        y_mode: np.ndarray | None = None,
        kind: str = "normalized",
        cat: Catalog | None = None,
    ) -> GraphEnsemble:
        """Fit conformal intervals (+ mode temperature) on held-out designs; see `calibration.py`."""
        from rover_sim.ml.calibration import Calibrator

        self.calibrator = None
        self.calibrator = Calibrator.fit(self.predict_designs(designs, mission, cat), y_score, y_mode, kind)
        return self

    def interval(
        self, designs: list[Design], mission: Mission, alpha: float = 0.05, cat: Catalog | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calibrated score interval for designs on a mission."""
        return self.predict_designs(designs, mission, cat).interval(alpha)
