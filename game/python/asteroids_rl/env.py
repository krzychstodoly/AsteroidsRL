"""Środowisko Gymnasium opakowujące grę Unity (most TCP, PythonBridge.cs).

Przykład:
    from asteroids_rl import AsteroidsEnv
    env = AsteroidsEnv()                 # Unity w Play Mode, port 5005
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    env.close()
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .connection import BridgeError, UnityConnection

# Mapowanie akcji dyskretnych (MultiDiscrete [3, 3, 2]) na sterowanie statkiem.
TURN_VALUES = (-1.0, 0.0, 1.0)     # 0 = w lewo (CCW), 1 = prosto, 2 = w prawo (CW)
THRUST_VALUES = (-1.0, 0.0, 1.0)   # 0 = hamulec, 1 = dryf, 2 = ciąg
SHOOT_VALUES = (0.0, 1.0)          # 0 = nie strzelaj, 1 = strzelaj


@dataclass(frozen=True)
class ObsLayout:
    """Opis układu wektora obserwacji (z wiadomości 'hello' od Unity)."""

    names: tuple[str, ...]
    self_size: int
    n_asteroids: int
    asteroid_features: int
    n_projectiles: int
    projectile_features: int
    n_hunters: int
    hunter_features: int
    n_pickups: int
    pickup_features: int
    sensor_range: float
    velocity_scale: float

    @property
    def size(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        """Indeks cechy po nazwie, np. layout.index('self.hp')."""
        return self.names.index(name)

    def split(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Dzieli płaski wektor na części: self (9,), asteroids (K,10), enemy_projectiles (K,6),
        hunters (K,8), pickups (K,7). Działa też dla batcha (..., size)."""
        obs = np.asarray(obs)
        lead = obs.shape[:-1]
        parts: dict[str, np.ndarray] = {}
        i = 0

        def take(key: str, count: int, feats: int | None):
            nonlocal i
            n = count * (feats or 1)
            chunk = obs[..., i:i + n]
            parts[key] = chunk if feats is None else chunk.reshape(*lead, count, feats)
            i += n

        take("self", self.self_size, None)
        take("asteroids", self.n_asteroids, self.asteroid_features)
        take("enemy_projectiles", self.n_projectiles, self.projectile_features)
        take("hunters", self.n_hunters, self.hunter_features)
        take("pickups", self.n_pickups, self.pickup_features)
        return parts


# Opcje gry na epizod (reset options / game_options); brak = ustawienia z gry.
GAME_OPTIONS = ("hunter_first_spawn", "hunter_health_scale")


class AsteroidsEnv(gym.Env):
    """Gra Asteroids (Unity) jako środowisko Gymnasium.

    Parametry:
        host, port          adres mostu w Unity (domyślnie 127.0.0.1:5005)
        frame_skip          liczba klatek gry na jedną akcję agenta
        dt                  czas jednej klatki (s); krok agenta = frame_skip * dt sekund gry
        max_episode_seconds limit długości epizodu w sekundach gry (truncation); 0 = brak
        action_mode         "multidiscrete" (domyślnie, [3,3,2]) albo "continuous" (Box(-1,1,(3,)))
        raw_state           True = info["state"] zawiera pełny stan świata (pozycje w układzie świata)
        reward_weights      słownik nadpisujący wagi nagrody (np. {"death_penalty": 20})
        autopilot           nazwa strategii ScriptedBrain z Unity (np. "Heuristic"); akcje agenta są wtedy
                            ignorowane, a faktyczne sterowanie jest w info["action_applied"]
        game_options        opcje gry stosowane w każdym epizodzie (można je zmieniać między epizodami
                            przez atrybut `game_options` albo reset(options=...)):
                              hunter_first_spawn  - po ilu sekundach pierwszy łowca (domyślnie 35)
                              hunter_health_scale - mnożnik HP łowców (domyślnie 1)
        obs_config          np. {"max_asteroids": 8, "max_enemy_projectiles": 8, "max_hunters": 3,
                            "max_pickups": 3, "sensor_range": 5.0}
        executable          ścieżka do zbudowanej gry (.exe); jeśli podana, env sam ją uruchamia
        headless            dla `executable`: uruchom bez grafiki (-batchmode -nographics)
        render_mode         "human" = spowalnia kroki do czasu rzeczywistego (podgląd w oknie gry)
    """

    metadata = {"render_modes": ["human"], "render_fps": 12.5}

    def __init__(self,
                 host: str = "127.0.0.1",
                 port: int = 5005,
                 frame_skip: int = 4,
                 dt: float = 0.02,
                 max_episode_seconds: float = 300.0,
                 action_mode: str = "multidiscrete",
                 raw_state: bool = False,
                 reward_weights: dict[str, float] | None = None,
                 autopilot: str | None = None,
                 game_options: dict[str, float] | None = None,
                 obs_config: dict[str, Any] | None = None,
                 executable: str | Path | None = None,
                 headless: bool = True,
                 connect_timeout: float = 60.0,
                 render_mode: str | None = None):
        super().__init__()
        if action_mode not in ("multidiscrete", "continuous"):
            raise ValueError("action_mode musi być 'multidiscrete' albo 'continuous'")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Nieobsługiwany render_mode: {render_mode}")

        self.action_mode = action_mode
        self.render_mode = render_mode
        self.reward_weights = dict(reward_weights or {})
        self.autopilot = autopilot
        self.game_options = self._check_game_options(dict(game_options or {}))
        self.episode_game_options: dict[str, float] = {}
        self._process: subprocess.Popen | None = None
        self._episode_over = True
        self._last_step_wall = 0.0

        if executable is not None:
            self._process = self._launch(Path(executable), port, headless)

        self._conn = UnityConnection(host, port, connect_timeout=connect_timeout)
        self._conn.connect()

        config = {
            "frame_skip": int(frame_skip),
            "dt": float(dt),
            "max_episode_seconds": float(max_episode_seconds),
            "raw_state": bool(raw_state),
            **(obs_config or {}),
        }
        hello = self._conn.request({"cmd": "hello", "config": config})
        self.hello = hello
        self.config = hello["config"]
        self.step_seconds = float(self.config["step_seconds"])
        self.metadata = {**self.metadata, "render_fps": 1.0 / self.step_seconds}
        self.reward_components = tuple(hello["reward_components"])
        self.default_reward_weights = dict(hello["reward_weights"])

        slots = hello["slots"]
        self.layout = ObsLayout(
            names=tuple(hello["obs_names"]),
            self_size=slots["self"],
            n_asteroids=slots["asteroids"], asteroid_features=slots["asteroid_features"],
            n_projectiles=slots["enemy_projectiles"], projectile_features=slots["enemy_projectile_features"],
            n_hunters=slots["hunters"], hunter_features=slots["hunter_features"],
            n_pickups=slots["pickups"], pickup_features=slots["pickup_features"],
            sensor_range=slots["sensor_range"], velocity_scale=slots["velocity_scale"],
        )
        self._obs_low = np.asarray(hello["obs_low"], dtype=np.float32)
        self._obs_high = np.asarray(hello["obs_high"], dtype=np.float32)
        self.observation_space = spaces.Box(self._obs_low, self._obs_high, dtype=np.float32)

        if action_mode == "multidiscrete":
            self.action_space = spaces.MultiDiscrete([3, 3, 2])
        else:
            self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)

    @staticmethod
    def _check_game_options(opts: dict[str, Any]) -> dict[str, Any]:
        bad = sorted(set(opts) - set(GAME_OPTIONS))
        if bad:
            raise ValueError(f"Nieznane opcje gry: {bad}. Dostępne: {list(GAME_OPTIONS)}")
        return opts

    # ------------------------------------------------------------------ API Gymnasium
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        # Każdy epizod ma własne ziarno wylosowane z generatora env -> cała seria epizodów
        # jest powtarzalna po jednym reset(seed=...).
        episode_seed = int(self.np_random.integers(0, 2**31 - 1))
        if seed is not None:
            episode_seed = int(seed)

        opts = dict(options or {})
        weights = {**self.reward_weights, **opts.pop("reward_weights", {})}
        unity_options: dict[str, Any] = {"reward_weights": weights}
        autopilot = opts.pop("autopilot", self.autopilot)
        if autopilot:
            unity_options["autopilot"] = autopilot
        if "max_episode_seconds" in opts:
            unity_options["max_episode_seconds"] = float(opts.pop("max_episode_seconds"))
        if "raw_state" in opts:      # pełny stan świata tylko w tym epizodzie (nagrywanie replayu)
            unity_options["raw_state"] = bool(opts.pop("raw_state"))
        game = self._check_game_options({**self.game_options,
                                         **{k: opts.pop(k) for k in list(opts) if k in GAME_OPTIONS}})
        game = {k: float(v) for k, v in game.items() if v is not None}
        unity_options.update(game)
        self.episode_game_options = game   # faktycznie użyte w tym epizodzie (np. do nagłówka replayu)
        if "announce" in opts:       # napis na ekranie gry: {"title": ..., "subtitle": ...}
            unity_options["announce"] = dict(opts.pop("announce"))
        if opts:
            raise ValueError(f"Nieznane opcje reset: {sorted(opts)}")

        reply = self._conn.request({"cmd": "reset", "seed": episode_seed, "options": unity_options})
        obs, _, _, _, info = self._unpack(reply)
        info["seed"] = episode_seed
        self._episode_over = False
        self._last_step_wall = time.perf_counter()
        return obs, info

    def step(self, action):
        return self.step_command(self.action_to_command(action))

    def step_command(self, command: Sequence[float]):
        """Krok z surową komendą [turn, thrust, shoot] (turn/thrust w [-1, 1], shoot 0/1),
        z pominięciem action_space. Używane przez odtwarzanie replayów."""
        if self._episode_over:
            raise RuntimeError("Epizod zakończony - wywołaj reset() przed kolejnym step().")
        command = [float(x) for x in command]
        if len(command) != 3:
            raise ValueError("Komenda musi mieć postać [turn, thrust, shoot].")
        self.last_command = command
        reply = self._conn.request({"cmd": "step", "action": command})
        obs, reward, terminated, truncated, info = self._unpack(reply)
        self._episode_over = terminated or truncated
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    def render(self):
        # Obraz renderuje Unity (okno gry / Game view). Tu tylko spowalniamy do czasu rzeczywistego.
        if self.render_mode == "human":
            wait = self.step_seconds - (time.perf_counter() - self._last_step_wall)
            if wait > 0:
                time.sleep(wait)
            self._last_step_wall = time.perf_counter()
        return None

    def close(self):
        try:
            if self._conn.connected:
                try:
                    self._conn.request({"cmd": "close"})
                except (BridgeError, OSError):
                    pass
        finally:
            self._conn.close()
            if self._process is not None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                self._process = None
        super().close()

    # ------------------------------------------------------------------ pomocnicze
    def action_to_command(self, action) -> list[float]:
        """Zamienia akcję z action_space na [turn, thrust, shoot] wysyłane do Unity.
        Akcja spoza przestrzeni -> ValueError (akcja niedozwolona)."""
        a = np.asarray(action)
        if self.action_mode == "multidiscrete":
            if a.shape != (3,) or not self.action_space.contains(a.astype(np.int64)) \
                    or not np.all(np.equal(np.mod(a, 1), 0)):
                raise ValueError(f"Niedozwolona akcja {action!r}: oczekiwano MultiDiscrete([3, 3, 2]).")
            t, th, s = (int(x) for x in a)
            return [TURN_VALUES[t], THRUST_VALUES[th], SHOOT_VALUES[s]]
        a = a.astype(np.float32)
        if a.shape != (3,) or not np.all(np.isfinite(a)) or np.any(np.abs(a) > 1.0 + 1e-6):
            raise ValueError(f"Niedozwolona akcja {action!r}: oczekiwano 3 liczb z [-1, 1].")
        return [float(a[0]), float(a[1]), 1.0 if a[2] > 0.0 else 0.0]

    def _unpack(self, reply: dict[str, Any]):
        obs = np.asarray(reply["obs"], dtype=np.float32)
        np.clip(obs, self._obs_low, self._obs_high, out=obs)
        info = dict(reply["info"])
        if "state" in reply:
            info["state"] = reply["state"]
        return obs, float(reply["reward"]), bool(reply["terminated"]), bool(reply["truncated"]), info

    @staticmethod
    def _launch(executable: Path, port: int, headless: bool) -> subprocess.Popen:
        if not executable.exists():
            raise FileNotFoundError(executable)
        args: list[str] = [str(executable), "-rlPort", str(port)]
        if headless:
            args += ["-batchmode", "-nographics"]
        log = executable.parent / f"unity_rl_{port}.log"
        args += ["-logFile", str(log)]
        return subprocess.Popen(args)


def make_env(**kwargs) -> AsteroidsEnv:
    """Skrót: AsteroidsEnv(**kwargs)."""
    return AsteroidsEnv(**kwargs)


def discrete_action_table() -> list[tuple[int, int, int]]:
    """Wszystkie 18 kombinacji MultiDiscrete([3,3,2]) - przydatne przy spłaszczaniu do Discrete(18)."""
    return [(t, th, s) for t in range(3) for th in range(3) for s in range(2)]


def describe_action(action: Sequence[int]) -> str:
    t, th, s = (int(x) for x in action)
    return f"{('lewo', 'prosto', 'prawo')[t]}/{('hamuj', 'dryf', 'ciąg')[th]}/{('-', 'strzał')[s]}"
