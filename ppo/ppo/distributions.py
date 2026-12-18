"""Rozkłady polityki z ręcznie liczonymi gradientami (jak w rl_deep.py).

MultiCategorical - akcja złożona z kilku niezależnych akcji dyskretnych (np. MultiDiscrete([3, 3, 2]):
    obrót, ciąg, strzał). Sieć zwraca sum(nvec) logitów, dzielonych na głowice; dla każdej głowicy softmax.
        log pi(a|s) = sum_h log pi_h(a_h|s),   H = sum_h H_h
    Dla nvec = [n] to zwykły rozkład kategoryczny (jak w laboratorium).
DiagGaussian - akcje ciągłe: pi(a|s) = N(mu(s), sigma^2), log sigma uczony niezależnie od stanu.

Wspólny interfejs:
    sample(out, rng)            -> (akcja do zapisu w buforze, akcja dla środowiska, log_prob)
    mode(out)                   -> akcja deterministyczna (ewaluacja)
    evaluate(out, actions)      -> (log_prob [M], entropia [M], cache)
    backward(dlp, ent_coef, M, cache) -> (dL/d(wyjście sieci), gradienty parametrów własnych rozkładu)
    gdzie dlp = dL/d(log pi) dla każdej próbki, a strata zawiera -ent_coef * mean(H).
"""

from __future__ import annotations

import math

import numpy as np


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


class MultiCategorical:
    discrete = True

    def __init__(self, nvec: list[int]):
        self.nvec = [int(n) for n in nvec]
        self.n_outputs = int(sum(self.nvec))
        self.act_dim = len(self.nvec)
        self.splits = np.cumsum(self.nvec)[:-1]
        self.params: list[np.ndarray] = []    # brak własnych parametrów

    def _heads(self, out: np.ndarray) -> list[np.ndarray]:
        return np.split(out, self.splits, axis=1)

    def sample(self, out: np.ndarray, rng: np.random.Generator):
        """out: [N, n_outputs] -> akcje [N, act_dim] (int), log_prob [N]."""
        N = out.shape[0]
        acts = np.zeros((N, self.act_dim), dtype=np.int64)
        lp = np.zeros(N)
        for h, z in enumerate(self._heads(out)):
            lpa = log_softmax(z)
            p = np.exp(lpa)
            # losowanie z odwrotnej dystrybuanty (wektorowo dla wielu środowisk)
            u = rng.random((N, 1))
            a = np.minimum((np.cumsum(p, axis=1) < u).sum(axis=1), self.nvec[h] - 1)
            acts[:, h] = a
            lp += lpa[np.arange(N), a]
        return acts, acts, lp

    def mode(self, out: np.ndarray) -> np.ndarray:
        return np.stack([z.argmax(axis=1) for z in self._heads(out)], axis=1)

    def evaluate(self, out: np.ndarray, actions: np.ndarray):
        M = out.shape[0]
        lp = np.zeros(M)
        ent = np.zeros(M)
        cache = []
        head_ent = []
        for h, z in enumerate(self._heads(out)):
            lpa = log_softmax(z)
            p = np.exp(lpa)
            a = actions[:, h].astype(np.int64)
            lp += lpa[np.arange(M), a]
            e = -(p * lpa).sum(1)
            ent += e
            head_ent.append(float(e.mean()))
            cache.append((lpa, p, a, e))
        return lp, ent, dict(heads=cache, head_entropy=head_ent)

    def backward(self, dlp: np.ndarray, ent_coef: float, M: int, cache):
        parts = []
        for lpa, p, a, e in cache["heads"]:
            onehot = np.zeros_like(p)
            onehot[np.arange(len(a)), a] = 1.0
            dz = dlp[:, None] * (onehot - p)                       # d log pi / d logity = onehot - p
            dz += ent_coef * p * (lpa + e[:, None]) / M            # -ent_coef * dH/dz
            parts.append(dz)
        return np.concatenate(parts, axis=1), []

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict):
        pass


class DiagGaussian:
    discrete = False

    def __init__(self, act_dim: int, init_log_std: float = -0.5, low: float = -1.0, high: float = 1.0):
        self.act_dim = int(act_dim)
        self.n_outputs = self.act_dim
        self.log_std = np.full(self.act_dim, float(init_log_std))
        self.params = [self.log_std]
        self.low, self.high = low, high

    def sample(self, out: np.ndarray, rng: np.random.Generator):
        std = np.exp(self.log_std)
        a = out + std * rng.normal(size=out.shape)
        lp = (-0.5 * (((a - out) / std) ** 2).sum(1) - self.log_std.sum()
              - 0.5 * self.act_dim * math.log(2 * math.pi))
        # do prawdopodobieństwa używamy akcji nieobciętej, do środowiska - obciętej
        return a, np.clip(a, self.low, self.high), lp

    def mode(self, out: np.ndarray) -> np.ndarray:
        return np.clip(out, self.low, self.high)

    def evaluate(self, out: np.ndarray, actions: np.ndarray):
        M = out.shape[0]
        std = np.exp(self.log_std)
        diff = actions - out
        lp = (-0.5 * ((diff / std) ** 2).sum(1) - self.log_std.sum()
              - 0.5 * self.act_dim * math.log(2 * math.pi))
        e = float(self.log_std.sum() + 0.5 * self.act_dim * (1 + math.log(2 * math.pi)))
        return lp, np.full(M, e), dict(diff=diff, std=std, head_entropy=[e])

    def backward(self, dlp: np.ndarray, ent_coef: float, M: int, cache):
        diff, std = cache["diff"], cache["std"]
        dmu = dlp[:, None] * diff / std ** 2
        dls = (dlp[:, None] * (diff ** 2 / std ** 2 - 1.0)).sum(0) - ent_coef
        return dmu, [dls]

    def state_dict(self) -> dict:
        return {"dist.log_std": self.log_std.copy()}

    def load_state_dict(self, state: dict):
        self.log_std[...] = state["dist.log_std"]
