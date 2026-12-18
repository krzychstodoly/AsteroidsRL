"""Test mostu Unity <-> Python. Wymaga gry w Play Mode (albo buildu z -rlPort).

    python scripts/check_env.py [--port 5005]

Sprawdza: zgodność z API Gymnasium, kształty i zakresy obserwacji, niedozwolone akcje,
powtarzalność (ten sam seed + te same akcje = ten sam epizod), zakończenie epizodu (śmierć),
limit czasu (truncation), zmianę wag nagrody, autopilota, zapis/odtworzenie replayu i szybkość symulacji.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asteroids_rl import AsteroidsEnv, BridgeError  # noqa: E402
from asteroids_rl.replay import ReplayRecorder, load_replay, play_in_unity  # noqa: E402

failures: list[str] = []


def check(cond: bool, msg: str):
    print(("  [OK]   " if cond else "  [FAIL] ") + msg)
    if not cond:
        failures.append(msg)


def rollout(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    trace = [obs]
    rewards = []
    for a in actions:
        obs, r, term, trunc, _ = env.step(a)
        trace.append(obs)
        rewards.append(r)
        if term or trunc:
            break
    return np.array(trace), np.array(rewards)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5005)
    args = ap.parse_args()

    env = AsteroidsEnv(port=args.port, max_episode_seconds=300)
    try:
        print("== Połączenie i opis ==")
        print(f"  obs: {env.observation_space.shape}, akcje: {env.action_space}, "
              f"krok = {env.step_seconds:.3f} s gry ({env.config['frame_skip']} klatek x {env.config['dt']} s)")
        print(f"  składowe nagrody: {env.reward_components}")
        print(f"  wagi nagrody: {env.default_reward_weights}")
        check(env.observation_space.shape == (env.layout.size,), "rozmiar obserwacji zgodny z opisem układu")

        print("== API Gymnasium (gymnasium.utils.env_checker) ==")
        from gymnasium.utils.env_checker import check_env
        try:
            check_env(env, skip_render_check=True)
            check(True, "check_env bez błędów")
        except Exception as e:  # noqa: BLE001
            check(False, f"check_env: {e!r}")

        print("== Reset i krok ==")
        obs, info = env.reset(seed=1)
        check(obs.dtype == np.float32 and env.observation_space.contains(obs), "obserwacja po reset w przestrzeni")
        check(info["episode_time"] == 0.0 and info["hp"] == info["hp_max"], "reset: czas 0, pełne HP")
        obs2, r, term, trunc, info = env.step(env.action_space.sample())
        check(env.observation_space.contains(obs2), "obserwacja po step w przestrzeni")
        check(abs(info["episode_time"] - env.step_seconds) < 1e-3,
              f"jeden krok = {env.step_seconds:.3f} s gry (jest {info['episode_time']:.4f})")
        parts = env.layout.split(obs2)
        print("  części obserwacji:", {k: v.shape for k, v in parts.items()})
        print("  widoczne asteroidy:", int(parts["asteroids"][:, 0].sum()), " info:",
              {k: info[k] for k in ("hp", "weapon", "n_asteroids", "difficulty_stage")})

        print("== Niedozwolone akcje ==")
        for bad in ([3, 0, 0], [0, -1, 0], [0, 0, 2], [1, 1], [0.5, 1, 1]):
            try:
                env.step(bad)
                check(False, f"akcja {bad} powinna być odrzucona")
            except ValueError:
                check(True, f"akcja {bad} odrzucona (ValueError)")

        print("== Powtarzalność (seed) ==")
        rng = np.random.default_rng(0)
        actions = [env.action_space.sample() for _ in range(300)]
        _ = rng
        t1, r1 = rollout(env, 123, actions)
        t2, r2 = rollout(env, 123, actions)
        n = min(len(t1), len(t2))
        diff = float(np.max(np.abs(t1[:n] - t2[:n]))) if n else 0.0
        check(len(t1) == len(t2) and diff < 1e-5,
              f"ten sam seed i akcje -> identyczny epizod ({len(t1)} vs {len(t2)} kroków, max różnica {diff:.2e})")
        t3, _ = rollout(env, 124, actions)
        n = min(len(t1), len(t3))
        check(float(np.max(np.abs(t1[:n] - t3[:n]))) > 1e-3, "inny seed -> inny epizod")

        print("== Koniec epizodu (śmierć, bezczynny agent) ==")
        obs, info = env.reset(seed=7)
        steps = 0
        term = trunc = False
        total = 0.0
        while not (term or trunc) and steps < 5000:
            obs, r, term, trunc, info = env.step([1, 1, 0])
            total += r
            steps += 1
        check(term and info["died"] and info["hp"] <= 0, f"terminated po śmierci ({info['episode_time']:.1f} s, {steps} kroków)")
        check(abs(total - info["episode_return"]) < 1e-2, f"suma nagród = episode_return ({total:.3f} vs {info['episode_return']:.3f})")
        comp_sum = sum(info["episode_reward_components"].values())
        check(abs(comp_sum - info["episode_return"]) < 1e-2, f"składowe nagrody sumują się do zwrotu ({comp_sum:.3f})")
        print("  składowe:", {k: round(v, 3) for k, v in info["episode_reward_components"].items()})
        try:
            env.step([1, 1, 0])
            check(False, "step po końcu epizodu powinien rzucić błąd")
        except RuntimeError:
            check(True, "step po końcu epizodu -> RuntimeError (wymagany reset)")

        print("== Limit czasu (truncation) ==")
        obs, info = env.reset(seed=3, options={"max_episode_seconds": 2.0})
        term = trunc = False
        while not (term or trunc):
            obs, r, term, trunc, info = env.step([1, 1, 0])
        check(trunc and not term, f"truncated po {info['episode_time']:.2f} s")

        print("== Wagi nagrody ==")
        obs, info = env.reset(seed=7, options={"reward_weights": {"death_penalty": 100.0}})
        term = trunc = False
        while not (term or trunc):
            obs, r, term, trunc, info = env.step([1, 1, 0])
        check(abs(info["episode_reward_components"]["death"] + 100.0) < 1e-3, "death_penalty=100 zastosowane")
        try:
            env.reset(seed=1, options={"reward_weights": {"nie_ma_takiej": 1.0}})
            check(False, "nieznana waga powinna dać błąd")
        except BridgeError:
            check(True, "nieznana waga -> BridgeError")

        print("== Autopilot (heurystyka z Unity) ==")
        obs, info = env.reset(seed=5, options={"autopilot": "Heuristic", "max_episode_seconds": 20})
        term = trunc = False
        moved = 0
        while not (term or trunc):
            obs, r, term, trunc, info = env.step([1, 1, 0])
            moved += int(any(abs(x) > 0 for x in info["action_applied"]))
        check(info["autopilot"] == "Heuristic" and moved > 0, f"autopilot steruje (aktywne akcje w {moved} krokach)")

        print("== Replay (zapis i odtworzenie) ==")
        with tempfile.TemporaryDirectory() as tmp:
            rec = ReplayRecorder(env, tmp, record_every=1, save_states=True, metadata={"test": True})
            rng = np.random.default_rng(7)
            # epizod z poprzednim epizodem 'w tle' - odtworzenie musi nie zależeć od historii sesji
            rec.reset(seed=77, options={"max_episode_seconds": 15})
            term = trunc = False
            while not (term or trunc):
                _, _, term, trunc, info = rec.step(rng.integers([0, 0, 0], [3, 3, 2]))
            replay = load_replay(info["replay_path"])
            check(replay.complete and replay.has_states and len(replay.steps) == info["episode_steps"] + 1,
                  f"replay zapisany ({len(replay.steps) - 1} kroków, stany: {replay.has_states})")
            res = play_in_unity(replay, env=env, speed=None, announce=False)
            check(res.ok, f"odtworzenie w Unity zgodne z zapisem ({res})")

        print("== Szybkość ==")
        env.reset(seed=11)
        n, t0 = 0, time.perf_counter()
        while n < 500:
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            n += 1
            if term or trunc:
                env.reset()
        el = time.perf_counter() - t0
        print(f"  {n / el:.0f} kroków/s  (= {n * env.step_seconds / el:.1f}x czasu rzeczywistego)")
    finally:
        env.close()

    print()
    if failures:
        print(f"NIEPOWODZENIA: {len(failures)}")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("Wszystkie testy przeszły.")


if __name__ == "__main__":
    main()
