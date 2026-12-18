"""Sieć neuronowa (MLP) z ręczną propagacją wsteczną i optymalizator Adam - czysty NumPy.

Na podstawie rl_deep.py z laboratorium "Algorytmy DQN i PPO" (R. Zajdel) - ta sama budowa
(warstwy w pełni połączone, aktywacja tanh/relu, wyjście liniowe, inicjalizacja N(0, gain/sqrt(n_in))),
rozszerzona o: zapis/odczyt parametrów i stanu optymalizatora (checkpointy, wznawianie uczenia).
"""

from __future__ import annotations

import math

import numpy as np


class MLP:
    """Sieć w pełni połączona: sizes = [wejście, ukryte..., wyjście]; aktywacja ukrytych 'tanh' lub 'relu';
    wyjście liniowe. forward(X, keep=True) zapamiętuje aktywacje do backward(dout)."""

    def __init__(self, sizes: list[int], rng: np.random.Generator, act: str = "tanh", out_gain: float = 1.0):
        if act not in ("tanh", "relu"):
            raise ValueError("act: 'tanh' albo 'relu'")
        self.sizes = list(sizes)
        self.act = act
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            last = i == len(sizes) - 2
            gain = out_gain if last else (math.sqrt(2.0) if act == "relu" else 1.0)
            self.W.append(rng.normal(0.0, gain / math.sqrt(n_in), (n_in, n_out)))
            self.b.append(np.zeros(n_out))
        self.cache: list[np.ndarray] | None = None

    @property
    def params(self) -> list[np.ndarray]:
        return [p for pair in zip(self.W, self.b) for p in pair]

    def n_params(self) -> int:
        return sum(p.size for p in self.params)

    def forward(self, X: np.ndarray, keep: bool = False) -> np.ndarray:
        H = X
        hs = [X]
        for i in range(len(self.W) - 1):
            Z = H @ self.W[i] + self.b[i]
            H = np.tanh(Z) if self.act == "tanh" else np.maximum(Z, 0.0)
            hs.append(H)
        out = H @ self.W[-1] + self.b[-1]
        if keep:
            self.cache = hs
        return out

    def backward(self, dout: np.ndarray) -> list[np.ndarray]:
        """dout = dL/d(wyjście); zwraca gradienty w kolejności params ([dW0, db0, dW1, db1, ...])."""
        hs = self.cache
        if hs is None:
            raise RuntimeError("backward() wymaga wcześniejszego forward(..., keep=True)")
        grads = []
        d = dout
        for i in range(len(self.W) - 1, -1, -1):
            grads.append(d.sum(0))          # db
            grads.append(hs[i].T @ d)       # dW
            if i > 0:
                d = d @ self.W[i].T
                d = d * (1.0 - hs[i] ** 2) if self.act == "tanh" else d * (hs[i] > 0)
        grads.reverse()
        return grads

    # ------------------------------------------------------------------ zapis / odczyt
    def state_dict(self, prefix: str) -> dict[str, np.ndarray]:
        return {f"{prefix}.p{i}": p.copy() for i, p in enumerate(self.params)}

    def load_state_dict(self, state: dict[str, np.ndarray], prefix: str):
        for i, p in enumerate(self.params):
            src = state[f"{prefix}.p{i}"]
            if src.shape != p.shape:
                raise ValueError(f"{prefix}.p{i}: kształt {src.shape} != {p.shape} (inna architektura sieci?)")
            p[...] = src


class Adam:
    """Adam z opcjonalnym obcinaniem normy gradientu (jak w rl_deep.py)."""

    def __init__(self, params: list[np.ndarray], lr: float = 1e-3, b1: float = 0.9, b2: float = 0.999,
                 eps: float = 1e-8, clip: float | None = None):
        self.params, self.lr, self.b1, self.b2, self.eps, self.clip = params, lr, b1, b2, eps, clip
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
        self.last_grad_norm = 0.0

    def step(self, grads: list[np.ndarray]):
        norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
        self.last_grad_norm = norm
        if self.clip is not None and norm > self.clip:
            grads = [g * (self.clip / (norm + 1e-12)) for g in grads]
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)

    def state_dict(self, prefix: str) -> dict[str, np.ndarray]:
        out = {f"{prefix}.t": np.array(self.t)}
        for i, (m, v) in enumerate(zip(self.m, self.v)):
            out[f"{prefix}.m{i}"] = m.copy()
            out[f"{prefix}.v{i}"] = v.copy()
        return out

    def load_state_dict(self, state: dict[str, np.ndarray], prefix: str):
        self.t = int(state[f"{prefix}.t"])
        for i, (m, v) in enumerate(zip(self.m, self.v)):
            m[...] = state[f"{prefix}.m{i}"]
            v[...] = state[f"{prefix}.v{i}"]
