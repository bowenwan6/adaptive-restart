"""psi(h | s): P(correct) if the trace thinks h more tokens and then answers.

Re-FORC (Zabounidis et al., ICML 2026) predicts this with a Beta head on frozen
penultimate-layer states over a grid t in {0, 512, ..., 8192}. Version 1 here
uses cheap online features (features.py) and a small numpy model trained with
masked binary cross-entropy on soft labels (the share of correct probe samples).

Labels come from one trajectory: y[h] at state (traj, p) is the grid probe at
p + h, or the end probe if the model closed </think> before p + h. Horizons
beyond a truncated trace are masked.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES, online_features

HORIZONS = (0, 512, 1024, 2048, 4096)


def decision_positions(traj, protocol, limit: int | None = None) -> list[int]:
    """Grid positions (<= limit) where this trajectory is an unfinished state."""
    top = traj.think_len if limit is None else min(limit, traj.think_len)
    return [p for p in range(protocol.chunk, top + 1, protocol.chunk) if traj.valid_prefix(p)]


def label_vector(traj, position: int, horizons=HORIZONS) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros(len(horizons))
    mask = np.zeros(len(horizons))
    for i, h in enumerate(horizons):
        target = position + h
        if traj.ended and target >= traj.think_len:
            probe = traj.end_probe()
        else:
            probe = traj.probe_at(target, "grid")
        value = probe.mean_correct() if probe is not None else None
        if value is not None:
            y[i], mask[i] = value, 1.0
    return y, mask


def build_examples(trajs, protocol, horizons=HORIZONS, use_probes: bool = True):
    X, Y, M, groups, meta = [], [], [], [], []
    for t in trajs:
        for p in decision_positions(t, protocol):
            y, m = label_vector(t, p, horizons)
            if not m.any():
                continue
            X.append(online_features(t, p, protocol, use_probes))
            Y.append(y)
            M.append(m)
            groups.append(t.uid)
            meta.append((t.uid, t.j, p))
    width = len(FEATURE_NAMES)
    return (np.asarray(X, float).reshape(-1, width), np.asarray(Y, float).reshape(-1, len(horizons)),
            np.asarray(M, float).reshape(-1, len(horizons)), np.asarray(groups), meta)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class Forecaster:
    """Multi-horizon logistic model (hidden=0) or one-hidden-layer MLP, trained with Adam."""

    def __init__(self, horizons=HORIZONS, hidden: int = 0, l2: float = 1e-3, lr: float = 0.03,
                 steps: int = 1500, seed: int = 0):
        self.horizons = tuple(horizons)
        self.hidden, self.l2, self.lr, self.steps, self.seed = hidden, l2, lr, steps, seed
        self.params_: dict[str, np.ndarray] | None = None

    # -- model -------------------------------------------------------------
    def _forward(self, params, Xs):
        if self.hidden:
            pre = Xs @ params["W1"] + params["b1"]
            act = np.maximum(pre, 0.0)
            return act @ params["W2"] + params["b2"], (pre, act)
        return Xs @ params["W"] + params["b"], None

    def _loss_grad(self, params, Xs, Y, M):
        logits, cache = self._forward(params, Xs)
        p = np.clip(_sigmoid(logits), 1e-7, 1 - 1e-7)
        denom = max(M.sum(), 1.0)
        bce = -(Y * np.log(p) + (1 - Y) * np.log(1 - p))
        weights = [k for k in params if k.startswith("W")]
        loss = float((M * bce).sum() / denom + self.l2 * sum((params[k] ** 2).sum() for k in weights))
        d_logits = M * (p - Y) / denom
        grads = {}
        if self.hidden:
            pre, act = cache
            grads["W2"] = act.T @ d_logits + 2 * self.l2 * params["W2"]
            grads["b2"] = d_logits.sum(0)
            d_act = d_logits @ params["W2"].T
            d_pre = d_act * (pre > 0)
            grads["W1"] = Xs.T @ d_pre + 2 * self.l2 * params["W1"]
            grads["b1"] = d_pre.sum(0)
        else:
            grads["W"] = Xs.T @ d_logits + 2 * self.l2 * params["W"]
            grads["b"] = d_logits.sum(0)
        return loss, grads

    def fit(self, X, Y, M) -> "Forecaster":
        X, Y, M = (np.asarray(a, float) for a in (X, Y, M))
        if len(X) == 0:
            raise ValueError("no training examples")
        self.mean_ = X.mean(0)
        self.std_ = X.std(0)
        self.std_[self.std_ < 1e-8] = 1.0
        Xs = (X - self.mean_) / self.std_
        rng = np.random.default_rng(self.seed)
        d, H = Xs.shape[1], Y.shape[1]
        rate = np.clip((Y * M).sum(0) / np.maximum(M.sum(0), 1.0), 0.02, 0.98)
        bias = np.log(rate / (1 - rate))
        if self.hidden:
            params = {"W1": rng.normal(0, 1 / np.sqrt(d), (d, self.hidden)), "b1": np.zeros(self.hidden),
                      "W2": rng.normal(0, 1 / np.sqrt(self.hidden), (self.hidden, H)), "b2": bias}
        else:
            params = {"W": np.zeros((d, H)), "b": bias}
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, self.steps + 1):
            loss, grads = self._loss_grad(params, Xs, Y, M)
            for k in params:
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
                m_hat = m[k] / (1 - beta1 ** step)
                v_hat = v[k] / (1 - beta2 ** step)
                params[k] = params[k] - self.lr * m_hat / (np.sqrt(v_hat) + eps)
        self.params_ = params
        self.train_loss_ = loss
        return self

    def predict(self, X) -> np.ndarray:
        if self.params_ is None:
            raise RuntimeError("fit the forecaster first")
        Xs = (np.asarray(X, float) - self.mean_) / self.std_
        return _sigmoid(self._forward(self.params_, Xs)[0])

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "horizons": list(self.horizons), "hidden": self.hidden, "l2": self.l2, "lr": self.lr,
            "steps": self.steps, "seed": self.seed, "feature_names": list(FEATURE_NAMES),
            "mean": self.mean_.tolist(), "std": self.std_.tolist(),
            "params": {k: v.tolist() for k, v in self.params_.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Forecaster":
        if tuple(data["feature_names"]) != FEATURE_NAMES:
            raise ValueError("feature set changed since this model was trained")
        model = cls(data["horizons"], data["hidden"], data["l2"], data["lr"], data["steps"], data["seed"])
        model.mean_, model.std_ = np.asarray(data["mean"]), np.asarray(data["std"])
        model.params_ = {k: np.asarray(v) for k, v in data["params"].items()}
        return model

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Forecaster":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# -- evaluation helpers --------------------------------------------------------

def auroc(scores, labels) -> float | None:
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):                      # average ranks for ties
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def expected_calibration_error(pred, y, bins: int = 10) -> float | None:
    pred, y = np.asarray(pred, float), np.asarray(y, float)
    if len(pred) == 0:
        return None
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(pred, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        sel = index == b
        if sel.any():
            total += sel.mean() * abs(pred[sel].mean() - y[sel].mean())
    return float(total)


def horizon_metrics(pred, Y, M, horizons=HORIZONS) -> list[dict]:
    rows = []
    for i, h in enumerate(horizons):
        sel = M[:, i] > 0
        p, y = pred[sel, i], Y[sel, i]
        rows.append({
            "horizon": h, "n": int(sel.sum()),
            "auroc": auroc(p, y >= 0.5) if sel.any() else None,
            "brier": float(((p - y) ** 2).mean()) if sel.any() else None,
            "ece": expected_calibration_error(p, y) if sel.any() else None,
        })
    return rows


def group_kfold(groups, k: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds that never split one problem's trajectories across train and validation."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    k = max(2, min(k, len(unique)))
    folds = np.array_split(unique, k)
    out = []
    for fold in folds:
        val = np.isin(groups, fold)
        out.append((np.where(~val)[0], np.where(val)[0]))
    return out


def cross_validate(X, Y, M, groups, k: int = 5, **model_kwargs) -> list[dict]:
    pred = np.zeros_like(np.asarray(Y, float))
    for train, val in group_kfold(groups, k):
        model = Forecaster(**model_kwargs).fit(X[train], Y[train], M[train])
        pred[val] = model.predict(X[val])
    return horizon_metrics(pred, Y, M, model_kwargs.get("horizons", HORIZONS))
