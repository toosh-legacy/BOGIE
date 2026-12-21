"""Calibrated uncertainty for the surrogates: conformal score intervals and temperature-scaled mode probabilities.

The ensembles' spread (`Prediction.score_std`) is a heuristic: on the corpus the
"mean +/- 2 sigma" band covers only 54-81 % of true scores, not 95 %. This
module turns it into intervals with a finite-sample coverage guarantee:

* **Split conformal** (Vovk et al. 2005; Lei et al. 2018). On a calibration set
  that the model never trained on, compute nonconformity scores
  s_i = |y_i - mu_i| and take q = the ceil((n+1)(1-alpha))-th smallest. Then
  [mu - q, mu + q] contains a fresh exchangeable y with probability >= 1-alpha.
* **Normalized conformal** ("CQR-style", Papadopoulos et al. 2008; Romano et al.
  2019 use quantile heads, we use the ensemble sigma as the local scale):
  s_i = |y_i - mu_i| / (sigma_i + eps), interval mu +/- q (sigma + eps). Same
  guarantee, but intervals are narrow where the ensemble agrees and wide where
  it does not.
* **Mondrian** (group-conditional) variant: one quantile per group (e.g.
  mission), falling back to the pooled quantile for unseen or tiny groups.

The guarantee is *marginal* and needs calibration and test rows to be
exchangeable. A mission the model never saw breaks that (distribution shift);
`scripts/ml/calibration_eval.py` measures how much, and shows that re-calibrating
on a few dozen simulated rows from the new mission restores coverage.

Mode probabilities are calibrated by **temperature scaling** (Guo et al. 2017):
one scalar T fitted by NLL on the calibration set, p <- softmax(log p / T).
`ece` is the standard top-label expected calibration error.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rover_sim.ml.surrogate import Prediction


def _z(alpha: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(1 - alpha / 2))


# ---------------------------------------------------------------------------- conformal intervals
@dataclass
class ConformalInterval:
    """Split / normalized conformal interval around a point prediction `mu` with scale `sigma`."""

    kind: str = "normalized"  # "split" | "normalized"
    min_group: int = 30
    eps: float = 0.0
    scores: np.ndarray = field(default_factory=lambda: np.zeros(0))  # sorted pooled nonconformity scores
    group_scores: dict = field(default_factory=dict)  # group -> sorted scores

    def __post_init__(self):
        if self.kind not in ("split", "normalized"):
            raise ValueError(f"kind must be 'split' or 'normalized', got {self.kind!r}")

    def _scale(self, sigma) -> np.ndarray:
        sigma = np.asarray(sigma, dtype=np.float64)
        return np.ones_like(sigma) if self.kind == "split" else sigma + self.eps

    def fit(self, mu, sigma, y, groups=None) -> ConformalInterval:
        """Store nonconformity scores from a held-out calibration set (overall and per group)."""
        mu, sigma, y = (np.asarray(a, dtype=np.float64) for a in (mu, sigma, y))
        if self.kind == "normalized":
            # eps keeps the score finite where members agree exactly; 10 % of the median spread
            self.eps = max(1e-6, 0.1 * float(np.median(sigma)))
        s = np.abs(y - mu) / self._scale(sigma)
        self.scores = np.sort(s)
        self.group_scores = {}
        if groups is not None:
            g = np.asarray(groups).astype(str)
            for k in np.unique(g):
                sk = s[g == k]
                if len(sk) >= self.min_group:
                    self.group_scores[str(k)] = np.sort(sk)
        return self

    @staticmethod
    def _q(sorted_scores: np.ndarray, alpha: float) -> float:
        n = len(sorted_scores)
        k = math.ceil((n + 1) * (1 - alpha))
        return float("inf") if k > n else float(sorted_scores[k - 1])

    def quantile(self, alpha: float, group: str | None = None) -> float:
        """Finite-sample conformal quantile at level ``1 - alpha``, using the group's own scores when that group was calibrated."""
        s = self.group_scores.get(str(group), self.scores) if group is not None else self.scores
        return self._q(s, alpha)

    def interval(
        self, mu, sigma, alpha: float = 0.05, groups=None, clip: tuple[float, float] | None = (0.0, 1.0)
    ) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper bounds ``mu -/+ q * scale`` at coverage ``1 - alpha``, clipped."""
        mu = np.asarray(mu, dtype=np.float64)
        scale = self._scale(sigma)
        if groups is None:
            q = np.full(len(mu), self.quantile(alpha))
        else:
            g = np.asarray(groups).astype(str)
            cache = {k: self.quantile(alpha, k) for k in np.unique(g)}
            q = np.array([cache[k] for k in g])
        lo, hi = mu - q * scale, mu + q * scale
        if clip is not None:
            lo, hi = np.clip(lo, *clip), np.clip(hi, *clip)
        return lo, hi

    def to_dict(self) -> dict:
        """JSON-ready state."""
        return {
            "kind": self.kind,
            "min_group": self.min_group,
            "eps": self.eps,
            "scores": self.scores.tolist(),
            "group_scores": {k: v.tolist() for k, v in self.group_scores.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> ConformalInterval:
        """Rebuild from ``to_dict`` output."""
        return cls(
            d["kind"],
            d["min_group"],
            d["eps"],
            np.asarray(d["scores"]),
            {k: np.asarray(v) for k, v in d["group_scores"].items()},
        )


# ---------------------------------------------------------------------------- classification calibration
def _log(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


@dataclass
class TemperatureScaler:
    """p <- softmax(log p / T); T fitted by minimising NLL on held-out labels."""

    T: float = 1.0

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> TemperatureScaler:
        """Fit the temperature T minimising NLL of held-out labels."""
        from scipy.optimize import minimize_scalar

        lp = _log(probs)
        y = np.asarray(labels, dtype=int)

        def nll(log_t):
            q = _softmax(lp / math.exp(log_t))
            return -float(np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)).mean())

        self.T = float(math.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))
        return self

    def apply(self, probs: np.ndarray) -> np.ndarray:
        """Rescale probabilities by ``softmax(log p / T)``."""
        return _softmax(_log(probs) / self.T)


def reliability(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    """Top-label reliability diagram data: per-bin mean confidence, accuracy, count."""
    p = np.asarray(probs, dtype=np.float64)
    conf, pred = p.max(1), p.argmax(1)
    hit = (pred == np.asarray(labels)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    out = {"edges": edges.tolist(), "conf": [], "acc": [], "count": []}
    for i in range(n_bins):
        m = b == i
        out["count"].append(int(m.sum()))
        out["conf"].append(float(conf[m].mean()) if m.any() else float("nan"))
        out["acc"].append(float(hit[m].mean()) if m.any() else float("nan"))
    return out


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error (top label, equal-width bins): sum_b |B|/n * |acc_b - conf_b|."""
    r = reliability(probs, labels, n_bins)
    n = sum(r["count"])
    return float(sum(c / n * abs(a - f) for c, a, f in zip(r["count"], r["acc"], r["conf"]) if c))


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log-likelihood of the true labels under predicted class probabilities."""
    p = np.asarray(probs)[np.arange(len(labels)), np.asarray(labels, dtype=int)]
    return float(-np.log(np.clip(p, 1e-12, 1)).mean())


# ---------------------------------------------------------------------------- bundle
@dataclass
class Calibrator:
    """Conformal score intervals + temperature-scaled modes, fitted on a calibration split."""

    conformal: ConformalInterval | None = None
    temperature: TemperatureScaler | None = None
    meta: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, pred, y_score, y_mode=None, kind: str = "normalized", groups=None) -> Calibrator:
        """`pred` is a raw (uncalibrated) `surrogate.Prediction` on the calibration rows."""
        cp = ConformalInterval(kind).fit(pred.score_mean, pred.score_std, y_score, groups)
        ts = TemperatureScaler().fit(pred.mode_probs, y_mode) if y_mode is not None else None
        return cls(cp, ts, {"n_calib": int(len(y_score)), "kind": kind, "groups": sorted(cp.group_scores)})

    def apply(self, pred, groups=None) -> Prediction:
        """Return a copy of `pred` whose `interval()` is conformal and whose mode_probs are temperature-scaled."""
        mp = self.temperature.apply(pred.mode_probs) if self.temperature is not None else pred.mode_probs
        return replace(pred, mode_probs=mp, mode_probs_raw=pred.mode_probs, calibrator=self, groups=groups)

    def interval(self, mu, sigma, alpha: float = 0.05, groups=None) -> tuple[np.ndarray, np.ndarray]:
        """Conformal interval from the wrapped ``ConformalInterval``."""
        return self.conformal.interval(mu, sigma, alpha, groups)

    def to_dict(self) -> dict:
        """JSON-ready state."""
        return {
            "conformal": self.conformal.to_dict() if self.conformal else None,
            "temperature": self.temperature.T if self.temperature else None,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Calibrator:
        """Rebuild from ``to_dict`` output."""
        return cls(
            ConformalInterval.from_dict(d["conformal"]) if d["conformal"] else None,
            TemperatureScaler(d["temperature"]) if d["temperature"] is not None else None,
            d.get("meta", {}),
        )

    def save(self, path: Path | str) -> Path:
        """Write the calibrator as JSON."""
        p = Path(path)
        p.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | str) -> Calibrator:
        """Read a calibrator written by ``save``."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------- reporting
def interval_report(mu, sigma, y, conformal: dict | None, alphas=(0.05, 0.1), groups=None) -> dict:
    """Coverage and mean width of: mean +/- 2 sigma, Gaussian z_{1-a/2} sigma, and each fitted conformal variant."""
    mu, sigma, y = (np.asarray(a, dtype=np.float64) for a in (mu, sigma, y))

    def cw(lo, hi):
        return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo))

    rep = {"n": int(len(y))}
    rep["coverage_2sigma"], rep["width_2sigma"] = cw(np.clip(mu - 2 * sigma, 0, 1), np.clip(mu + 2 * sigma, 0, 1))
    for a in alphas:
        z = _z(a)
        rep[f"coverage_gauss_{a}"], rep[f"width_gauss_{a}"] = cw(
            np.clip(mu - z * sigma, 0, 1), np.clip(mu + z * sigma, 0, 1)
        )
        for name, cp in (conformal or {}).items():
            rep[f"coverage_{name}_{a}"], rep[f"width_{name}_{a}"] = cw(*cp.interval(mu, sigma, a, groups))
    return rep
