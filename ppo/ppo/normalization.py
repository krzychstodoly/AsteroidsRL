"""Normalizacja obserwacji i skalowanie nagród (bieżące statystyki, równoległy algorytm Welforda).

- ObsNormalizer: (obs - mean) / std z obcięciem do [-clip, clip]. Obserwacje z gry są już znormalizowane,
  więc domyślnie wyłączone (cfg.norm_obs) - opcja do eksperymentów.
- RewardScaler: dzieli nagrodę przez odchylenie standardowe zdyskontowanego zwrotu (jak w popularnych
  implementacjach PPO). Nie przesuwa nagrody (zachowuje znak kary za śmierć), jedynie skaluje.
"""

from __future__ import annotations

import numpy as np


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape)
        self.var = np.ones(shape)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        b_mean, b_var, b_count = x.mean(0), x.var(0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    def state_dict(self, prefix: str) -> dict:
        return {f"{prefix}.mean": self.mean.copy(), f"{prefix}.var": self.var.copy(),
                f"{prefix}.count": np.array(self.count)}

    def load_state_dict(self, state: dict, prefix: str):
        self.mean = state[f"{prefix}.mean"].copy()
        self.var = state[f"{prefix}.var"].copy()
        self.count = float(state[f"{prefix}.count"])


class ObsNormalizer:
    def __init__(self, obs_dim: int, enabled: bool, clip: float = 10.0):
        self.enabled = enabled
        self.clip = clip
        self.rms = RunningMeanStd((obs_dim,))

    def __call__(self, obs: np.ndarray, update: bool = False) -> np.ndarray:
        if not self.enabled:
            return obs
        if update:
            self.rms.update(obs)
        return np.clip((obs - self.rms.mean) / np.sqrt(self.rms.var + 1e-8), -self.clip, self.clip)

    def state_dict(self) -> dict:
        return self.rms.state_dict("obs_rms")

    def load_state_dict(self, state: dict):
        if "obs_rms.mean" in state:
            self.rms.load_state_dict(state, "obs_rms")


class RewardScaler:
    def __init__(self, n_envs: int, gamma: float, enabled: bool, clip: float = 10.0):
        self.enabled = enabled
        self.gamma = gamma
        self.clip = clip
        self.ret = np.zeros(n_envs)
        self.rms = RunningMeanStd(())

    def __call__(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return rewards
        self.ret = self.ret * self.gamma + rewards
        self.rms.update(self.ret)
        self.ret[dones.astype(bool)] = 0.0
        return np.clip(rewards / np.sqrt(self.rms.var + 1e-8), -self.clip, self.clip)

    @property
    def scale(self) -> float:
        return float(np.sqrt(self.rms.var + 1e-8)) if self.enabled else 1.0

    def state_dict(self) -> dict:
        return self.rms.state_dict("rew_rms")

    def load_state_dict(self, state: dict):
        if "rew_rms.mean" in state:
            self.rms.load_state_dict(state, "rew_rms")
