"""Bufor rolloutu i GAE (Generalized Advantage Estimation) dla wielu środowisk równolegle.

Dane mają kształt [n_steps, n_envs, ...]. Jak w rl_deep.py:
  - przy przerwaniu czasowym (truncated) do nagrody dodajemy gamma * V(s_następny) (bootstrap),
    a krok traktujemy jako koniec trajektorii (done = 1),
  - przy terminacji (śmierć) wartość następnego stanu = 0.
    delta_t = r_t + gamma * V(s_{t+1}) * (1 - d_t) - V(s_t)
    A_t     = delta_t + gamma * lambda * (1 - d_t) * A_{t+1}
    R_t     = A_t + V(s_t)
"""

from __future__ import annotations

import numpy as np


class RolloutBuffer:
    def __init__(self, n_steps: int, n_envs: int, obs_dim: int, act_dim: int, act_dtype=np.float64):
        self.n_steps, self.n_envs = n_steps, n_envs
        self.obs = np.zeros((n_steps, n_envs, obs_dim))
        self.actions = np.zeros((n_steps, n_envs, act_dim), dtype=act_dtype)
        self.logp = np.zeros((n_steps, n_envs))
        self.values = np.zeros((n_steps, n_envs))
        self.rewards = np.zeros((n_steps, n_envs))
        self.dones = np.zeros((n_steps, n_envs))
        self.advantages = np.zeros((n_steps, n_envs))
        self.returns = np.zeros((n_steps, n_envs))
        self.i = 0

    def add(self, obs, actions, logp, values, rewards, dones):
        i = self.i
        self.obs[i], self.actions[i], self.logp[i] = obs, actions, logp
        self.values[i], self.rewards[i], self.dones[i] = values, rewards, dones
        self.i += 1

    @property
    def full(self) -> bool:
        return self.i >= self.n_steps

    def compute_gae(self, last_values: np.ndarray, gamma: float, lam: float):
        adv = np.zeros(self.n_envs)
        for t in range(self.n_steps - 1, -1, -1):
            nonterm = 1.0 - self.dones[t]
            next_v = self.values[t + 1] if t < self.n_steps - 1 else last_values
            delta = self.rewards[t] + gamma * next_v * nonterm - self.values[t]
            adv = delta + gamma * lam * nonterm * adv
            self.advantages[t] = adv
        self.returns = self.advantages + self.values

    def flat(self) -> dict[str, np.ndarray]:
        n = self.n_steps * self.n_envs
        return dict(obs=self.obs.reshape(n, -1), actions=self.actions.reshape(n, -1),
                    logp=self.logp.reshape(n), values=self.values.reshape(n),
                    advantages=self.advantages.reshape(n), returns=self.returns.reshape(n))

    def reset(self):
        self.i = 0
