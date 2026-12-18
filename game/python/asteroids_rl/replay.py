"""Zapis i odtwarzanie przebiegu gry (replay) - odpowiednik zapisu partii szachowej.

Gra jest deterministyczna: to samo ziarno + ten sam ciąg akcji = ten sam epizod co do bitu.
Dlatego replay to (jak w notacji szachowej) pozycja startowa (ziarno + konfiguracja) i lista ruchów.
Opcjonalnie każdy rekord zawiera też pełny stan świata, co pozwala obejrzeć partię bez Unity
(viewer.py) i analizować ją w Pythonie.

FORMAT PLIKU  (*.replay.jsonl albo *.replay.jsonl.gz) - JSON Lines, jeden obiekt w linii:

  1. nagłówek
     {"type": "header", "format": "asteroids-replay", "version": 1, "created": "...",
      "seed": 123, "autopilot": null,
      "env": {"dt": 0.02, "frame_skip": 4, "step_seconds": 0.08, "max_episode_seconds": 300},
      "reward_weights": {...}, "game": {"protocol": 1, "game_version": "...", "unity_version": "..."},
      "obs": {"size": 182, "names_crc": "..."}, "has_states": true, "metadata": {"epoch": 200, ...}}

  2. rekord kroku t = 0, 1, 2, ...  (t = 0: stan po resecie, bez akcji)
     {"type": "step", "t": 5, "frame": 20, "time": 0.4,
      "a": [turn, thrust, shoot],     # komenda wysłana do gry w kroku t (prowadzi ze stanu t-1 do t)
      "agent_action": [2, 2, 1],      # akcja agenta przed zamianą na komendę (np. MultiDiscrete)
      "r": 0.0008,                    # nagroda za przejście t-1 -> t
      "h": "1a2b3c4d",                # suma kontrolna obserwacji (CRC32 float32) - wykrywa rozjazd
      "i": {"hp": 100, "weapon_tier": 1, ...},   # wybrane statystyki
      "rc": {"asteroid_kill": 2},     # niezerowe składowe nagrody
      "s": {...}}                     # pełny stan świata po kroku (opcjonalnie)

  3. stopka
     {"type": "footer", "steps": 812, "terminated": true, "truncated": false,
      "episode_time": 64.96, "episode_return": 12.3, "stats": {...}}

Klatka gry odpowiadająca rekordowi: frame = t * frame_skip.
"""

from __future__ import annotations

import datetime as _dt
import gzip
import io
import json
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import gymnasium as gym
import numpy as np

FORMAT_NAME = "asteroids-replay"
FORMAT_VERSION = 1
REPLAY_SUFFIX = ".replay.jsonl.gz"

# statystyki z info zapisywane w każdym kroku (krótko, żeby plik był mały)
STEP_INFO_KEYS = ("hp", "weapon_tier", "kills_asteroids", "kills_hunters", "episode_return", "difficulty_stage")
FOOTER_INFO_KEYS = ("episode_time", "episode_steps", "episode_return", "died", "hp", "weapon", "weapon_tier",
                    "kills_asteroids", "kills_hunters", "asteroids_rammed", "hits_taken", "damage_taken",
                    "pickups_health", "pickups_weapon", "weapon_upgrades", "weapon_downgrades", "shots_fired",
                    "difficulty_stage", "episode_reward_components")


# ======================================================================= narzędzia

def obs_digest(obs) -> str:
    """Suma kontrolna obserwacji (CRC32 bajtów float32) - 8 znaków hex."""
    return f"{zlib.crc32(np.ascontiguousarray(obs, dtype=np.float32).tobytes()) & 0xFFFFFFFF:08x}"


def _jsonable(x):
    """Zamienia typy numpy na zwykłe typy Pythona."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    return x


def _round_floats(x, nd: int):
    """Zaokrągla liczby w zagnieżdżonej strukturze (zmniejsza plik; stan służy do podglądu)."""
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, list):
        return [_round_floats(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: _round_floats(v, nd) for k, v in x.items()}
    return x


def _open_text(path: Path, mode: str):
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, mode + "b"), encoding="utf-8")
    return open(path, mode, encoding="utf-8")


# ======================================================================= zapis

class ReplayWriter:
    """Zapisuje jeden epizod do pliku replayu (strumieniowo - krok po kroku)."""

    def __init__(self, path: str | Path, header: dict[str, Any]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = _open_text(self.path, "w")
        self.steps = 0
        h = {"type": "header", "format": FORMAT_NAME, "version": FORMAT_VERSION,
             "created": _dt.datetime.now().isoformat(timespec="seconds"), **header}
        self._write(h)

    def _write(self, obj: dict[str, Any]):
        self._f.write(json.dumps(_jsonable(obj), ensure_ascii=False, separators=(",", ":")))
        self._f.write("\n")

    def write_step(self, record: dict[str, Any]):
        self._write({"type": "step", **record})
        self.steps += 1

    def close(self, footer: dict[str, Any] | None = None):
        if self._f is None:
            return
        self._write({"type": "footer", "steps": self.steps, **(footer or {})})
        self._f.close()
        self._f = None


# ======================================================================= odczyt

@dataclass
class Replay:
    """Wczytany replay: nagłówek, lista rekordów kroków i stopka."""

    header: dict[str, Any]
    steps: list[dict[str, Any]]
    footer: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def seed(self) -> int:
        return int(self.header["seed"])

    @property
    def autopilot(self) -> str | None:
        return self.header.get("autopilot")

    @property
    def step_seconds(self) -> float:
        return float(self.header["env"]["step_seconds"])

    @property
    def frame_skip(self) -> int:
        return int(self.header["env"]["frame_skip"])

    @property
    def metadata(self) -> dict[str, Any]:
        return self.header.get("metadata", {})

    @property
    def has_states(self) -> bool:
        return all("s" in s for s in self.steps)

    @property
    def complete(self) -> bool:
        return bool(self.footer) and not self.footer.get("incomplete", False)

    @property
    def actions(self) -> list[list[float]]:
        """Komendy kroków 1..n (bez rekordu startowego)."""
        return [s["a"] for s in self.steps[1:]]

    @property
    def rewards(self) -> np.ndarray:
        return np.array([s.get("r", 0.0) for s in self.steps[1:]], dtype=np.float64)

    def __len__(self) -> int:
        return len(self.steps)

    def summary(self) -> str:
        f = self.footer
        end = ("śmierć" if f.get("terminated") else "limit czasu" if f.get("truncated")
               else "przerwany" if f.get("incomplete") else "?")
        meta = ", ".join(f"{k}={v}" for k, v in self.metadata.items())
        return (f"seed={self.seed} kroki={len(self.steps) - 1} czas={f.get('episode_time', 0):.1f}s "
                f"zwrot={f.get('episode_return', 0):.2f} koniec={end} "
                f"asteroidy={f.get('stats', {}).get('kills_asteroids', '?')} "
                f"łowcy={f.get('stats', {}).get('kills_hunters', '?')} "
                f"stany={'tak' if self.has_states else 'nie'}" + (f"  [{meta}]" if meta else ""))


def load_replay(path: str | Path) -> Replay:
    path = Path(path)
    header: dict[str, Any] | None = None
    steps: list[dict[str, Any]] = []
    footer: dict[str, Any] = {}
    with _open_text(path, "r") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            kind = obj.get("type")
            if kind == "header":
                header = obj
            elif kind == "step":
                steps.append(obj)
            elif kind == "footer":
                footer = obj
            else:
                raise ValueError(f"{path}:{n}: nieznany typ rekordu {kind!r}")
    if header is None or header.get("format") != FORMAT_NAME:
        raise ValueError(f"{path}: to nie jest plik replayu ({FORMAT_NAME}).")
    if header.get("version", 0) > FORMAT_VERSION:
        raise ValueError(f"{path}: wersja formatu {header['version']} jest nowsza niż obsługiwana ({FORMAT_VERSION}).")
    return Replay(header, steps, footer, path)


def list_replays(directory: str | Path) -> list[Path]:
    d = Path(directory)
    return sorted(list(d.glob("*.replay.jsonl.gz")) + list(d.glob("*.replay.jsonl")))


# ======================================================================= nagrywanie

def _unwrap(env: gym.Env):
    from .env import AsteroidsEnv
    base = env.unwrapped
    if not isinstance(base, AsteroidsEnv):
        raise TypeError("ReplayRecorder wymaga środowiska AsteroidsEnv (może być opakowane wrapperami).")
    return base


class ReplayRecorder(gym.Wrapper):
    """Wrapper nagrywający epizody do plików replayu.

    Parametry:
        directory      katalog na pliki
        record_every   nagrywaj co N-ty epizod (1 = każdy, 0 = żaden) - gdy nie podano `should_record`
        should_record  funkcja (indeks_epizodu) -> bool, decyduje czy nagrać epizod (indeks od 0)
        save_states    True = zapisuj pełny stan świata w każdym kroku (podgląd bez Unity, większy plik);
                       False = tylko akcje (mały plik, odtwarzanie przez symulację w Unity)
        metadata       słownik albo funkcja () -> słownik dopisywana do nagłówka, np. lambda: {"epoch": epoch}
        name_prefix    przedrostek nazwy pliku
        state_decimals zaokrąglenie liczb w zapisanym stanie

    Ścieżka ostatniego zapisanego pliku: recorder.last_path, a w ostatnim kroku epizodu info["replay_path"].
    Dodatkowo `recorder.record_next()` wymusza nagranie najbliższego epizodu.
    """

    def __init__(self, env: gym.Env, directory: str | Path = "replays", *, record_every: int = 1,
                 should_record: Callable[[int], bool] | None = None, save_states: bool = True,
                 metadata: dict[str, Any] | Callable[[], dict[str, Any]] | None = None,
                 name_prefix: str = "episode", state_decimals: int = 4):
        super().__init__(env)
        self.base = _unwrap(env)
        self.directory = Path(directory)
        self.record_every = record_every
        self.should_record = should_record
        self.save_states = save_states
        self.metadata = metadata
        self.name_prefix = name_prefix
        self.state_decimals = state_decimals
        self.episode_index = -1
        self.last_path: Path | None = None
        self._writer: ReplayWriter | None = None
        self._force_next = False
        self._t = 0

    def record_next(self):
        self._force_next = True

    def _wants(self, idx: int) -> bool:
        if self._force_next:
            return True
        if self.should_record is not None:
            return bool(self.should_record(idx))
        return self.record_every > 0 and idx % self.record_every == 0

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        self._abort_current()
        self.episode_index += 1
        recording = self._wants(self.episode_index)
        self._force_next = False

        opts = dict(options or {})
        if recording and self.save_states:
            opts["raw_state"] = True
        obs, info = self.env.reset(seed=seed, options=opts)

        if recording:
            meta = self.metadata() if callable(self.metadata) else dict(self.metadata or {})
            meta.setdefault("episode_index", self.episode_index)
            weights = {**self.base.default_reward_weights, **self.base.reward_weights,
                       **(options or {}).get("reward_weights", {})}
            autopilot = (options or {}).get("autopilot", self.base.autopilot)
            max_sec = (options or {}).get("max_episode_seconds", self.base.config["max_episode_seconds"])
            header = {
                "seed": info["seed"],
                "autopilot": autopilot,
                "env": {"dt": self.base.config["dt"], "frame_skip": self.base.config["frame_skip"],
                        "step_seconds": self.base.step_seconds, "max_episode_seconds": max_sec,
                        "action_mode": self.base.action_mode},
                "reward_weights": weights,
                "game_options": dict(self.base.episode_game_options),
                "game": {"protocol": self.base.hello.get("protocol"),
                         "game_version": self.base.hello.get("game_version"),
                         "unity_version": self.base.hello.get("unity_version")},
                "obs": {"size": self.base.layout.size,
                        "names_crc": f"{zlib.crc32(','.join(self.base.layout.names).encode()) & 0xFFFFFFFF:08x}"},
                "has_states": self.save_states,
                "metadata": meta,
            }
            name = f"{self.name_prefix}{self.episode_index:06d}_seed{info['seed']}{REPLAY_SUFFIX}"
            self._writer = ReplayWriter(self.directory / name, header)
            self._t = 0
            self._write(obs, info, action=None, agent_action=None, reward=0.0)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self._writer is not None:
            self._t += 1
            self._write(obs, info, action=list(self.base.last_command), agent_action=action, reward=reward)
            if terminated or truncated:
                path = self._finish(info, terminated, truncated)
                info = dict(info)
                info["replay_path"] = str(path)
        return obs, reward, terminated, truncated, info

    def close(self):
        self._abort_current()
        super().close()

    # ---------------------------------------------------------------- wewnętrzne
    def _write(self, obs, info, action, agent_action, reward):
        rec: dict[str, Any] = {
            "t": self._t,
            "frame": self._t * self.base.config["frame_skip"],
            "time": round(float(info.get("episode_time", 0.0)), 5),
            "a": action,
            "r": float(reward),
            "h": obs_digest(obs),
            "i": {k: info[k] for k in STEP_INFO_KEYS if k in info},
        }
        if agent_action is not None:
            rec["agent_action"] = _jsonable(agent_action)
        rc = {k: v for k, v in info.get("reward_components", {}).items() if v}
        if rc:
            rec["rc"] = rc
        if self.save_states and "state" in info:
            rec["s"] = _round_floats(info["state"], self.state_decimals)
        self._writer.write_step(rec)

    def _finish(self, info, terminated: bool, truncated: bool) -> Path:
        footer = {"terminated": terminated, "truncated": truncated,
                  "episode_time": info.get("episode_time"), "episode_return": info.get("episode_return"),
                  "stats": {k: info[k] for k in FOOTER_INFO_KEYS if k in info}}
        self._writer.close(footer)
        self.last_path = self._writer.path
        self._writer = None
        return self.last_path

    def _abort_current(self):
        """Epizod przerwany przed końcem (reset/close w trakcie) - zamknij plik jako niekompletny."""
        if self._writer is not None:
            self._writer.close({"incomplete": True})
            self.last_path = self._writer.path
            self._writer = None


# ======================================================================= odtwarzanie w Unity

@dataclass
class ReplayCheck:
    steps_played: int
    mismatches: int
    first_mismatch: int | None
    reward_diff: float
    ended_same: bool

    @property
    def ok(self) -> bool:
        return self.mismatches == 0 and self.ended_same

    def __str__(self) -> str:
        if self.ok:
            return f"ZGODNY: {self.steps_played} kroków odtworzonych identycznie."
        return (f"ROZJAZD: {self.mismatches} niezgodnych kroków (pierwszy: t={self.first_mismatch}), "
                f"różnica sumy nagród {self.reward_diff:.4f}, koniec zgodny: {self.ended_same}")


def play_in_unity(replay: Replay, env=None, *, port: int = 5005, speed: float | None = 1.0,
                  verify: bool = True, announce: bool = True, record_states_to: str | Path | None = None,
                  on_step: Callable[[int, dict], None] | None = None) -> ReplayCheck:
    """Odtwarza replay w grze (symulacja od nowa z tym samym ziarnem i akcjami).

    speed            1.0 = czas rzeczywisty, 2.0 = 2x szybciej, None = najszybciej jak się da
    verify           porównuj sumy kontrolne obserwacji z zapisanymi (wykrywa rozjazd, np. po zmianie gry)
    announce         pokaż na ekranie gry napis REPLAY z metadanymi
    record_states_to zapisz przy okazji nowy replay z pełnymi stanami (np. z replayu 'tylko akcje')
    """
    from .env import AsteroidsEnv

    h = replay.header
    own_env = env is None
    if own_env:
        env = AsteroidsEnv(port=port, frame_skip=h["env"]["frame_skip"], dt=h["env"]["dt"],
                           max_episode_seconds=h["env"]["max_episode_seconds"])
    base = env.unwrapped
    if abs(base.config["dt"] - h["env"]["dt"]) > 1e-9 or base.config["frame_skip"] != h["env"]["frame_skip"]:
        raise ValueError("Środowisko ma inne dt/frame_skip niż nagranie - utwórz je z wartościami z nagłówka.")

    writer: ReplayWriter | None = None
    try:
        opts: dict[str, Any] = {"reward_weights": h.get("reward_weights", {}),
                                "max_episode_seconds": h["env"]["max_episode_seconds"]}
        opts.update(h.get("game_options", {}))   # np. curriculum łowców (brak w starszych nagraniach)
        if replay.autopilot:
            opts["autopilot"] = replay.autopilot
        if announce:
            meta = ", ".join(f"{k} {v}" for k, v in replay.metadata.items() if k != "episode_index")
            opts["announce"] = {"title": "REPLAY", "subtitle": meta or f"seed {replay.seed}"}
        if record_states_to is not None:
            opts["raw_state"] = True
            writer = ReplayWriter(record_states_to, {k: v for k, v in h.items()
                                                     if k not in ("type", "format", "version", "created")}
                                  | {"has_states": True})

        obs, info = base.reset(seed=replay.seed, options=opts)
        mismatches, first = 0, None

        def check(t: int, obs_now):
            nonlocal mismatches, first
            if verify and t < len(replay.steps) and replay.steps[t].get("h") != obs_digest(obs_now):
                mismatches += 1
                if first is None:
                    first = t

        def save(t: int, obs_now, info_now, cmd, r):
            if writer is not None:
                src = replay.steps[t]
                rec = {"t": t, "frame": t * replay.frame_skip, "time": info_now.get("episode_time", 0.0),
                       "a": cmd, "r": r, "h": obs_digest(obs_now),
                       "i": {k: info_now[k] for k in STEP_INFO_KEYS if k in info_now},
                       "s": _round_floats(info_now.get("state", {}), 4)}
                if "agent_action" in src:
                    rec["agent_action"] = src["agent_action"]
                writer.write_step(rec)

        check(0, obs)
        save(0, obs, info, None, 0.0)
        total_r = 0.0
        term = trunc = False
        t_wall = time.perf_counter()
        t = 0
        for t in range(1, len(replay.steps)):
            cmd = replay.steps[t]["a"]
            obs, r, term, trunc, info = base.step_command(cmd if not replay.autopilot else [0.0, 0.0, 0.0])
            total_r += r
            check(t, obs)
            save(t, obs, info, cmd, r)
            if on_step is not None:
                on_step(t, info)
            if speed:
                t_wall += replay.step_seconds / speed
                wait = t_wall - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            if term or trunc:
                break

        f = replay.footer
        ended_same = (not f or f.get("incomplete")) or (
            bool(f.get("terminated")) == term and bool(f.get("truncated")) == trunc and t == len(replay.steps) - 1)
        if writer is not None:
            writer.close({"terminated": term, "truncated": trunc, "episode_time": info.get("episode_time"),
                          "episode_return": info.get("episode_return"),
                          "stats": {k: info[k] for k in FOOTER_INFO_KEYS if k in info}})
            writer = None
        return ReplayCheck(t, mismatches, first, abs(total_r - float(replay.rewards.sum())), bool(ended_same))
    finally:
        if writer is not None:
            writer.close({"incomplete": True})
        if own_env:
            env.close()


def iter_states(replay: Replay) -> Iterable[tuple[int, dict[str, Any]]]:
    """Iteruje po (t, stan) - wygodne do analizy w Pythonie."""
    for rec in replay.steps:
        if "s" in rec:
            yield rec["t"], rec["s"]
