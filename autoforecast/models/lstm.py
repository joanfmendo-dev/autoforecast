"""LSTM (PyTorch) with per-window normalisation, phase features and a direct multi-step head."""
from __future__ import annotations

import copy
import time

import numpy as np

from .base import Model

WIN_CAP = 3000


class LSTMModel(Model):
    family = "lstm"
    name = "lstm"
    label = "LSTM (PyTorch)"
    complexity = 6

    def __init__(self, ctx, params=None):
        super().__init__(ctx, params)
        import torch
        self.torch = torch
        torch.set_num_threads(max(1, ctx.cfg.n_jobs))
        ip = int(round(ctx.p_main)) if ctx.p_main else 7
        self.params.setdefault("hidden", 32)
        self.params.setdefault("lr", 0.005)
        self.params.setdefault("window_mult", 2.0)
        self.params.setdefault("dropout", 0.0)
        self.per = [p for p in ctx.periods[:2] if p >= 2]
        self.base_p = ip
        self.state = None
        self.loss_curve = None
        self.nets = []

    def _L(self):
        raw = int(round(self.params["window_mult"] * self.base_p)) if self.ctx.p_main else 24
        return int(min(max(raw, self.ctx.H, 8), 120))

    def min_obs(self):
        return self._L() + 3 * self.ctx.H + 20

    def tune(self, tune_origins):
        def space(t):
            return dict(hidden=t.suggest_categorical("hidden", [16, 32, 64]),
                        lr=t.suggest_float("lr", 1e-3, 1e-2, log=True),
                        window_mult=t.suggest_categorical("window_mult", [1.0, 2.0, 3.0]),
                        dropout=t.suggest_categorical("dropout", [0.0, 0.1]))
        best, _ = self.search(space, tune_origins, self.ctx.preset["lstm_trials"], default=dict(self.params))
        self.params = best

    # -- data -------------------------------------------------------------------------------------
    def _phase(self, t):
        if not self.per:
            return np.empty((len(t), 0))
        return np.column_stack([f(2 * np.pi * np.mod(t, p) / p) for p in self.per for f in (np.sin, np.cos)])

    def _windows(self, ends, with_target):
        z, H, L = self.ctx.z, self.ctx.H, self._L()
        ends = np.asarray(ends)
        idx = ends[:, None] - np.arange(L - 1, -1, -1)[None, :]
        w = z[idx]
        mu, sd = w.mean(1, keepdims=True), w.std(1, keepdims=True) + 1e-6
        xn = (w - mu) / sd
        ph = np.stack([self._phase(idx[:, j]) for j in range(L)], 1) if self.per else np.zeros((len(ends), L, 0))
        X = np.concatenate([xn[:, :, None], ph], 2).astype(np.float32)
        y = None
        if with_target:
            y = ((z[ends[:, None] + np.arange(1, H + 1)[None, :]] - mu) / sd).astype(np.float32)
        return X, y, mu[:, 0], sd[:, 0]

    def _new_net(self, seed):
        torch, nn = self.torch, self.torch.nn
        torch.manual_seed(seed)
        n_in = 1 + 2 * len(self.per)

        class Net(nn.Module):
            def __init__(s, hid, H, drop):
                super().__init__()
                s.rnn = nn.LSTM(n_in, hid, batch_first=True)
                s.drop = nn.Dropout(drop)
                s.out = nn.Linear(hid, H)

            def forward(s, x):
                h, _ = s.rnn(x)
                return s.out(s.drop(h[:, -1]))
        return Net(self.params["hidden"], self.ctx.H, self.params["dropout"])

    def _train(self, net, X, y, epochs, lr, record=False):
        torch = self.torch
        n = len(X)
        nv = max(8, int(0.15 * n)) if n > 60 else 0
        Xt, yt = torch.from_numpy(X[: n - nv]), torch.from_numpy(y[: n - nv])
        Xv, yv = (torch.from_numpy(X[n - nv:]), torch.from_numpy(y[n - nv:])) if nv else (None, None)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        lossf = torch.nn.L1Loss()
        best, best_state, bad, curve = np.inf, None, 0, []
        g = torch.Generator().manual_seed(self.ctx.seed)
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(Xt), generator=g)
            tl = 0.0
            for i in range(0, len(Xt), 64):
                b = perm[i:i + 64]
                opt.zero_grad()
                loss = lossf(net(Xt[b]), yt[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                tl += loss.item() * len(b)
            net.eval()
            if nv:
                with torch.no_grad():
                    vl = lossf(net(Xv), yv).item()
            else:
                vl = tl / len(Xt)
            curve.append((tl / len(Xt), vl))
            if vl < best - 1e-5:
                best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= 5:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        return curve

    def fit(self, o):
        ctx = self.ctx
        L, H = self._L(), ctx.H
        last = o - H
        lo = max(L - 1, last - WIN_CAP + 1)
        ends = np.arange(lo, last + 1)
        X, y, _, _ = self._windows(ends, True)
        cold = not self.nets
        epochs = ctx.preset["lstm_epochs"] if cold else ctx.preset["lstm_warm_epochs"]
        if cold:
            self.nets = [self._new_net(ctx.seed + s) for s in range(ctx.preset["lstm_seeds"])]
        curves = [self._train(n, X, y, epochs, self.params["lr"] * (1.0 if cold else 0.5)) for n in self.nets]
        if cold:
            self.loss_curve = curves[0]
        self.o = o
        self.last_fit_o = o

    def predict(self):
        torch = self.torch
        X, _, mu, sd = self._windows(np.array([self.o]), False)
        preds = []
        for n in self.nets:
            n.eval()
            with torch.no_grad():
                preds.append(n(torch.from_numpy(X)).numpy()[0])
        return np.median(np.stack(preds), 0) * sd[0] + mu[0]

    def clone(self, params):
        return type(self)(self.ctx, params)

    def describe(self):
        p = self.params
        return (f"1-layer LSTM, hidden {p['hidden']}, window {self._L()} steps, lr {p['lr']:.2g}, dropout {p['dropout']}, "
                f"{self.ctx.preset['lstm_seeds']} seed(s) (median)")

    def explain(self, fig_dir):
        out = []
        if self.loss_curve:
            lc = np.array(self.loss_curve)
            out.append(dict(kind="lines", title="Training and validation loss (first fit, normalised L1)",
                            x=list(range(1, len(lc) + 1)), xlabel="epoch", ylabel="L1 loss",
                            series={"train": list(lc[:, 0]), "validation (latest 15% of windows)": list(lc[:, 1])}))
        out.append(dict(kind="text", text="Models are warm-started across consecutive origins, so each rolling fit is "
                                         "short; early stopping uses the most recent windows as validation."))
        if self.trials:
            out.append(dict(kind="trials", trials=self.trials))
        return out
