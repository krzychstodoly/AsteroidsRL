"""Agenci bazowi (baseline) do porównań z agentem uczącym się. To NIE jest PPO.

Każdy agent ma metodę act(obs, info) -> akcja z MultiDiscrete([3, 3, 2]):
    [turn (0=lewo, 1=prosto, 2=prawo), thrust (0=hamuj, 1=dryf, 2=ciąg), shoot (0/1)]
"""

from __future__ import annotations

import math

import numpy as np

from .env import ObsLayout


class RandomAgent:
    """Losowa akcja w każdym kroku (dolna granica odniesienia)."""

    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def act(self, obs, info=None):
        return np.array([self.rng.integers(3), self.rng.integers(3), self.rng.integers(2)])


class ConstantAgent:
    """Zawsze ta sama akcja, np. 'leć prosto i strzelaj' (sprawdza proste exploity)."""

    def __init__(self, action=(1, 2, 1), name: str = "thrust_shoot"):
        self.action = np.asarray(action)
        self.name = name

    def reset(self, seed: int | None = None):
        pass

    def act(self, obs, info=None):
        return self.action.copy()


class HeuristicAgent:
    """Ręczne reguły działające wyłącznie na wektorze obserwacji (ta sama informacja co agent RL):
    1. unik: jeśli coś (asteroida/pocisk/łowca) jest blisko i się zbliża -> skręt w bok + ciąg,
    2. cel: najbliższy łowca, inaczej najbliższa asteroida -> obrót w jego stronę, strzał gdy wycelowany,
    3. pickup: gdy nic nie grozi, leć po lepszą broń albo apteczkę (przy niskim HP).
    """

    name = "heuristic"

    def __init__(self, layout: ObsLayout, aim_tolerance: float = 0.12,
                 danger_distance: float = 0.22, seed: int | None = None):
        self.layout = layout
        self.aim_tolerance = aim_tolerance
        self.danger_distance = danger_distance

    def reset(self, seed: int | None = None):
        pass

    @staticmethod
    def _turn_towards(x: float, y: float, tol: float) -> tuple[int, float]:
        angle = math.atan2(x, y)  # 0 = na wprost, + = po prawej
        if angle > tol:
            return 2, angle
        if angle < -tol:
            return 0, angle
        return 1, angle

    def act(self, obs, info=None):
        p = self.layout.split(obs)
        me = p["self"]
        threats = [p["asteroids"], p["enemy_projectiles"], p["hunters"]]

        # 1. unik
        for group in threats:
            for row in group:
                present, x, y, vx, vy, dist = row[:6]
                if present < 0.5 or dist > self.danger_distance:
                    continue
                approaching = (x * vx + y * vy) < 0.0
                if approaching:
                    # skręć tak, by obiekt znalazł się z boku, i uciekaj ciągiem
                    turn = 0 if x > 0 else 2
                    return np.array([turn, 2, 1])

        # 3. pickup (gdy nic nie grozi)
        hp = me[3]
        for row in p["pickups"]:
            present, x, y, dist, is_health, is_weapon, tier_delta = row
            if present < 0.5:
                continue
            wanted = (is_weapon > 0.5 and tier_delta > 0) or (is_health > 0.5 and hp < 0.7)
            if wanted:
                turn, angle = self._turn_towards(x, y, 0.25)
                thrust = 2 if abs(angle) < 0.6 else 1
                return np.array([turn, thrust, 0])

        # 2. cel
        target = None
        for group in (p["hunters"], p["asteroids"]):
            present = group[:, 0] > 0.5
            if present.any():
                target = group[np.argmax(present)]  # sloty są posortowane od najbliższego
                break
        if target is None:
            return np.array([1, 1, 0])

        x, y, dist = target[1], target[2], target[5]
        turn, angle = self._turn_towards(x, y, self.aim_tolerance)
        shoot = 1 if abs(angle) < self.aim_tolerance * 2 else 0
        thrust = 0 if dist < 0.4 else 1  # za blisko -> hamuj
        return np.array([turn, thrust, shoot])


class UnityAutopilot:
    """Heurystyka wbudowana w grę (ScriptedBrain w Unity, ma pełny dostęp do stanu świata).
    Używana przez env z opcją autopilot - akcja zwracana tutaj jest ignorowana przez Unity."""

    def __init__(self, strategy: str = "Heuristic"):
        self.strategy = strategy
        self.name = f"unity_{strategy.lower()}"

    def reset(self, seed: int | None = None):
        pass

    def act(self, obs, info=None):
        return np.array([1, 1, 0])
