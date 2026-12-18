"""Opcjonalne wrappery Gymnasium."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import discrete_action_table


class FlatDiscreteActions(gym.ActionWrapper):
    """Spłaszcza MultiDiscrete([3, 3, 2]) do Discrete(18).

    Przydatne, jeśli implementacja PPO obsługuje tylko jedną głowicę kategoryczną.
    Kolejność akcji: discrete_action_table() -> (turn, thrust, shoot).
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        if not isinstance(env.action_space, spaces.MultiDiscrete):
            raise TypeError("FlatDiscreteActions wymaga action_mode='multidiscrete'.")
        self.table = np.asarray(discrete_action_table(), dtype=np.int64)
        self.action_space = spaces.Discrete(len(self.table))

    def action(self, action):
        return self.table[int(action)]


class EpisodeStats(gym.Wrapper):
    """Zbiera statystyki epizodu w info["episode_stats"] na ostatnim kroku epizodu
    (czas przeżycia, zwrot, zestrzelenia, obrażenia...). Ułatwia logowanie w pętli PPO."""

    KEYS = ("episode_time", "episode_return", "kills_asteroids", "kills_hunters", "damage_taken",
            "hits_taken", "pickups_health", "pickups_weapon", "weapon_upgrades", "weapon_downgrades",
            "weapon_tier", "shots_fired", "episode_steps", "died")

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            info = dict(info)
            info["episode_stats"] = {k: info[k] for k in self.KEYS if k in info}
            info["episode_stats"]["truncated"] = truncated
        return obs, reward, terminated, truncated, info
