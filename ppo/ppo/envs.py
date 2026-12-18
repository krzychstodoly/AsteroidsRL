"""Tworzenie środowisk i wektor środowisk.

Specyfikacja środowiska (spec["env"], spec["env_kw"]):
  "asteroids"   - gra Unity przez most TCP (pakiet asteroids_rl). env_kw: port / ports (lista portów,
                  po jednym na instancję gry), frame_skip, dt, max_episode_seconds, action_mode
                  ("multidiscrete" | "continuous"), reward_weights, obs_config, executable, headless.
  "cartpole", "ballbeam", "mountaincar"
                - środowiska z laboratorium (lab/rl_deep.py) - do szybkiego sprawdzenia poprawności PPO.

Wszystkie środowiska mają interfejs Gymnasium: reset(seed=None) -> (obs, info),
step(a) -> (obs, r, terminated, truncated, info).
"""

from __future__ import annotations

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAB_ENVS = ("cartpole", "ballbeam", "mountaincar")


# ======================================================================= środowiska z laboratorium
class LabEnv:
    """Adapter środowisk z rl_deep.py (reset(rng) / step -> 4 wartości) do interfejsu Gymnasium."""

    def __init__(self, name: str, **kw):
        lab = PROJECT_ROOT / "lab"
        if not (lab / "rl_deep.py").exists():
            raise FileNotFoundError("Brak lab/rl_deep.py (biblioteka z laboratorium) - skopiuj ją do katalogu lab/.")
        if str(lab) not in sys.path:
            sys.path.insert(0, str(lab))
        rl = importlib.import_module("rl_deep")
        self.env = rl.make_env(name, **kw)
        self.name = name
        self.obs_dim = self.env.obs_dim
        self.scale = np.asarray(self.env.obs_scale, dtype=np.float64)   # normalizacja wejścia jak w rl_deep
        if self.env.discrete:
            self.action_spec = {"type": "multidiscrete", "nvec": [int(self.env.n_actions)]}
        else:
            self.action_spec = {"type": "continuous", "dim": int(self.env.act_dim), "low": -1.0, "high": 1.0}
        self.rng = np.random.default_rng()
        self.t = 0
        self.ret = 0.0

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t, self.ret = 0, 0.0
        return self.env.reset(self.rng) / self.scale, {}

    def step(self, action):
        a = action[0] if self.env.discrete else np.asarray(action, dtype=np.float64)
        obs, r, term, trunc = self.env.step(int(a) if self.env.discrete else a)
        self.t += 1
        self.ret += r
        return obs / self.scale, float(r), bool(term), bool(trunc), {"episode_steps": self.t}

    def close(self):
        pass


# ======================================================================= gra Asteroids
def _action_spec_from_space(space) -> dict:
    from gymnasium import spaces
    if isinstance(space, spaces.MultiDiscrete):
        return {"type": "multidiscrete", "nvec": [int(n) for n in space.nvec]}
    if isinstance(space, spaces.Discrete):
        return {"type": "multidiscrete", "nvec": [int(space.n)]}
    if isinstance(space, spaces.Box):
        return {"type": "continuous", "dim": int(np.prod(space.shape)),
                "low": space.low.astype(float).tolist(), "high": space.high.astype(float).tolist()}
    raise ValueError(f"nieobsługiwana przestrzeń akcji: {space}")


class AsteroidsAdapter:
    """AsteroidsEnv (+ opcjonalnie ReplayRecorder) z jednolitym interfejsem."""

    def __init__(self, port: int, replay_dir: str | Path | None = None, replay_states: bool = True,
                 replay_metadata=None, **kw):
        from asteroids_rl import AsteroidsEnv
        self.base = AsteroidsEnv(port=port, **kw)
        self.env = self.base
        self.recorder = None
        if replay_dir is not None:
            from asteroids_rl.replay import ReplayRecorder
            self.recorder = ReplayRecorder(self.base, replay_dir, should_record=lambda ep: False,
                                           save_states=replay_states, metadata=replay_metadata,
                                           name_prefix="ep")
            self.env = self.recorder
        self.obs_dim = int(self.base.observation_space.shape[0])
        self.action_spec = _action_spec_from_space(self.base.action_space)
        self.name = "asteroids"

    def reset(self, seed: int | None = None, options: dict | None = None):
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        a = np.asarray(action)
        if self.action_spec["type"] == "multidiscrete":
            a = a.astype(np.int64)
        return self.env.step(a)

    def record_next(self):
        if self.recorder is not None:
            self.recorder.record_next()

    def set_game_options(self, opts: dict | None):
        """Opcje gry (np. hunter_first_spawn) od następnego resetu."""
        self.base.game_options = self.base._check_game_options(dict(opts or {}))

    def get_game_options(self) -> dict:
        return dict(self.base.game_options)

    def close(self):
        self.env.close()


def make_env(name: str, env_kw: dict[str, Any], index: int = 0, replay_dir=None, replay_metadata=None):
    kw = dict(env_kw)
    if name == "asteroids":
        ports = kw.pop("ports", None)
        port = int(ports[index]) if ports else int(kw.pop("port", 5005)) + index
        kw.pop("port", None)
        replay_states = kw.pop("replay_states", True)
        return AsteroidsAdapter(port, replay_dir=replay_dir if index == 0 else None,
                                replay_states=replay_states, replay_metadata=replay_metadata, **kw)
    if name in LAB_ENVS:
        kw.pop("ports", None)
        kw.pop("port", None)
        kw.pop("replay_states", None)
        return LabEnv(name, **kw)
    raise ValueError(f"nieznane środowisko {name!r} (asteroids | {' | '.join(LAB_ENVS)})")


# ======================================================================= wektor środowisk
class VecEnv:
    """n środowisk krokowanych razem (dla gry: n instancji Unity na różnych portach, równolegle w wątkach).

    Po końcu epizodu środowisko jest od razu resetowane (kolejne ziarno z jego generatora);
    step zwraca obserwację PO resecie, a w infos[i]["final_obs"] - ostatnią obserwację epizodu
    (potrzebną do bootstrapu przy przerwaniu czasowym).
    """

    def __init__(self, envs: list, threads: bool = True):
        self.envs = envs
        self.n = len(envs)
        self.obs_dim = envs[0].obs_dim
        self.action_spec = envs[0].action_spec
        self.pool = ThreadPoolExecutor(max_workers=self.n) if threads and self.n > 1 else None
        self.ep_return = np.zeros(self.n)
        self.ep_len = np.zeros(self.n, dtype=np.int64)

    def _map(self, fn, *iters):
        if self.pool is None:
            return list(map(fn, *iters))
        return list(self.pool.map(fn, *iters))

    def reset(self, seeds: list[int | None]):
        res = self._map(lambda e, s: e.reset(seed=s), self.envs, seeds)
        self.ep_return[:] = 0
        self.ep_len[:] = 0
        return np.stack([np.asarray(o, dtype=np.float64) for o, _ in res])

    def step(self, actions: np.ndarray):
        def one(env, a):
            obs, r, term, trunc, info = env.step(a)
            final = None
            if term or trunc:
                final = np.asarray(obs, dtype=np.float64)
                obs, _ = env.reset()
            return np.asarray(obs, dtype=np.float64), r, term, trunc, info, final

        res = self._map(one, self.envs, list(actions))
        obs = np.stack([r[0] for r in res])
        rew = np.array([r[1] for r in res], dtype=np.float64)
        term = np.array([r[2] for r in res], dtype=bool)
        trunc = np.array([r[3] for r in res], dtype=bool)
        infos = []
        self.ep_return += rew
        self.ep_len += 1
        for i, r in enumerate(res):
            info = dict(r[4])
            if r[5] is not None:
                info["final_obs"] = r[5]
                info["episode"] = {"return": float(self.ep_return[i]), "length": int(self.ep_len[i])}
                self.ep_return[i] = 0.0
                self.ep_len[i] = 0
            infos.append(info)
        return obs, rew, term, trunc, infos

    def record_next(self):
        if hasattr(self.envs[0], "record_next"):
            self.envs[0].record_next()

    def set_game_options(self, opts: dict | None):
        for e in self.envs:
            if hasattr(e, "set_game_options"):
                e.set_game_options(opts)

    def close(self):
        for e in self.envs:
            try:
                e.close()
            except Exception:  # noqa: BLE001
                pass
        if self.pool is not None:
            self.pool.shutdown(wait=False)
