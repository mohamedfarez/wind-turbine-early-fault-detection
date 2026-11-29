"""Normal-behaviour autoencoder (paper, Section 4.1).

The autoencoder is trained on normal training data only and reconstructs every
sensor. A large reconstruction error means the turbine behaves differently from
what it learned as normal.

Two thresholding strategies from the paper:

* ``adaptive`` (wind farms A, B): a small regression network predicts the *expected*
  reconstruction error eps(x) for the current operating point; a timestamp is an
  anomaly when error > eps(x) + gamma. This avoids false alarms in operating
  regimes that are simply harder to reconstruct.
* ``fixed`` (wind farm C): one threshold that maximises F0.5 between validation
  normal data and the abnormal-status training data.

Assumption (not stated in the paper): tanh hidden activations, linear output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import fbeta_score
from sklearn.neural_network import MLPRegressor
from torch import nn


def build_autoencoder(n_features: int, hidden: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    sizes = [n_features, *hidden]
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.Tanh()]
    layers.append(nn.Linear(sizes[-1], n_features))
    return nn.Sequential(*layers)


class AutoencoderDetector:
    def __init__(self, hidden: list[int] | None = None, learning_rate: float = 1e-3, noise: float = 0.0,
                 batch_size: int = 64, max_epochs: int = 200, patience: int = 3, val_fraction: float = 0.25,
                 threshold: str = "adaptive", gamma: float = 0.3, threshold_hidden: int = 30,
                 fixed_quantile_fallback: float = 0.99, seed: int = 0, device: str | None = None,
                 verbose: bool = False):
        self.hidden = hidden or [40, 15, 40]
        self.learning_rate, self.noise = learning_rate, noise
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.val_fraction = val_fraction
        if threshold not in ("adaptive", "fixed"):
            raise ValueError("threshold must be 'adaptive' or 'fixed'")
        self.threshold, self.gamma, self.threshold_hidden = threshold, gamma, threshold_hidden
        self.fixed_quantile_fallback = fixed_quantile_fallback
        self.seed, self.verbose = seed, verbose
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------ scoring
    def reconstruction_error(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr = torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)
        self.net_.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(arr), 4096):
                batch = arr[i:i + 4096]
                out.append(torch.sqrt(((self.net_(batch) - batch) ** 2).mean(dim=1)).cpu().numpy())
        return np.concatenate(out) if out else np.empty(0)

    # ------------------------------------------------------------------ training
    def _train_ae(self, x_tr: np.ndarray, x_val: np.ndarray) -> None:
        torch.manual_seed(self.seed)
        self.net_ = build_autoencoder(x_tr.shape[1], self.hidden).to(self.device)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.learning_rate)
        xt = torch.as_tensor(x_tr, device=self.device)
        xv = torch.as_tensor(x_val, device=self.device)
        best, best_state, bad = np.inf, None, 0
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        for epoch in range(self.max_epochs):
            self.net_.train()
            perm = torch.randperm(len(xt), generator=gen)
            for i in range(0, len(xt), self.batch_size):
                batch = xt[perm[i:i + self.batch_size]]
                inp = batch + self.noise * torch.randn_like(batch) if self.noise > 0 else batch
                loss = ((self.net_(inp) - batch) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                val = ((self.net_(xv) - xv) ** 2).mean().item()
            if self.verbose:
                print(f"epoch {epoch:3d}  val_mse={val:.5f}")
            if val < best - 1e-7:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.epochs_ = epoch + 1

    def fit(self, x_normal: pd.DataFrame, x_abnormal: pd.DataFrame | None = None):
        x = np.asarray(x_normal, dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(x))
        n_val = max(int(len(x) * self.val_fraction), 1)
        val_idx, tr_idx = idx[:n_val], idx[n_val:]
        self._train_ae(x[tr_idx], x[val_idx])

        val_err = self.reconstruction_error(x[val_idx])
        if self.threshold == "adaptive":
            self.eps_model_ = MLPRegressor(hidden_layer_sizes=(self.threshold_hidden,), activation="relu",
                                           solver="adam", max_iter=300, early_stopping=True,
                                           random_state=self.seed)
            self.eps_model_.fit(x[val_idx], val_err)
        else:
            self.threshold_ = self._fit_fixed_threshold(val_err, x_abnormal)
        return self

    def _fit_fixed_threshold(self, val_err: np.ndarray, x_abnormal: pd.DataFrame | None) -> float:
        if x_abnormal is None or len(x_abnormal) == 0:
            return float(np.quantile(val_err, self.fixed_quantile_fallback))
        ab_err = self.reconstruction_error(x_abnormal)
        scores = np.concatenate([val_err, ab_err])
        labels = np.concatenate([np.zeros(len(val_err), bool), np.ones(len(ab_err), bool)])
        candidates = np.quantile(scores, np.linspace(0.5, 0.999, 200))
        f = [fbeta_score(labels, scores > t, beta=0.5, zero_division=0.0) for t in candidates]
        return float(candidates[int(np.argmax(f))])

    # ------------------------------------------------------------------ predict
    def anomaly_score(self, x: pd.DataFrame) -> np.ndarray:
        """Score > 0 means anomaly."""
        err = self.reconstruction_error(x)
        if self.threshold == "adaptive":
            return err - (self.eps_model_.predict(np.asarray(x, dtype=np.float32)) + self.gamma)
        return err - self.threshold_

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.anomaly_score(x) > 0
