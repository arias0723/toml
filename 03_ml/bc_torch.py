"""PyTorch helpers for Module D and Part E.

Import this module BEFORE bc_common / sklearn. On macOS, Anaconda's scikit-learn and pip's
PyTorch each ship an OpenMP runtime; if sklearn's is loaded first, multithreaded torch
operations crash with a segmentation fault. Loading torch first avoids it.
"""

import torch
import torch.nn as nn
import numpy as np

DEVICE = "cpu"   # the data are tiny (≈3,000 × 16): the CPU is faster than moving batches to the GPU


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def mlp(p, hidden=(32,), dropout=0.0):
    """Feed-forward network: p inputs -> hidden ReLU layers (optional dropout) -> 1 linear output."""
    layers, d = [], p
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


class LSTMRegressor(nn.Module):
    """Reads a window (batch, time, features) and predicts from the hidden state at the last step."""

    def __init__(self, p, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=p, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class FlatMLP(nn.Module):
    """The same window, flattened into one vector (time order is just more input columns)."""

    def __init__(self, p, window, hidden=(32, 32), dropout=0.0):
        super().__init__()
        self.net = mlp(p * window, hidden, dropout)

    def forward(self, x):
        return self.net(x.reshape(len(x), -1))


def _t(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def train_torch(model, Xtr, ytr, Xva=None, yva=None, epochs=100, lr=1e-3, batch_size=64,
                weight_decay=0.0, patience=None, seed=0):
    """Adam + MSE. Returns per-epoch training and monitoring loss (MSE, in the target space).

    Xva/yva is the MONITORING set (used for the curves and, if patience is set, for early stopping:
    stop after `patience` epochs without improvement and restore the best weights).
    """
    set_seed(seed)
    Xtr, ytr = _t(Xtr), _t(ytr).view(-1, 1)
    has_va = Xva is not None
    if has_va:
        Xva, yva = _t(Xva), _t(yva).view(-1, 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    hist_tr, hist_va, best, best_state, best_epoch, wait = [], [], np.inf, None, 0, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for s in range(0, len(Xtr), batch_size):
            b = perm[s:s + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[b]), ytr[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            hist_tr.append(loss_fn(model(Xtr), ytr).item())
            if has_va:
                hist_va.append(loss_fn(model(Xva), yva).item())
        if patience is not None and has_va:
            if hist_va[-1] < best:
                best, best_epoch, wait = hist_va[-1], epoch + 1, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.best_epoch = best_epoch
    return np.array(hist_tr), np.array(hist_va)


def predict_torch(model, X):
    model.eval()
    with torch.no_grad():
        return model(_t(X)).numpy().ravel()
