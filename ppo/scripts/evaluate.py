"""Ewaluacja zapisanego modelu (checkpoint .npz) na grze lub środowisku z laboratorium.

    python -m scripts.evaluate wyniki/ppo_baza/PPO/seed0/checkpoints/best.npz --episodes 20
    python -m scripts.evaluate <ckpt> --episodes 3 --replays wyniki/oglad      # + zapis replayów
    python -m scripts.evaluate <ckpt> --stochastic --seed 2000
    python -m scripts.evaluate <ckpt> --watch --speed 1                        # gra w Unity w czasie rzeczywistym

--watch: epizody są odtwarzane w Unity z prędkością --speed (gra w oknie Play Mode / buildu),
czyli "na żywo" widać zachowanie agenta. Replaye obejrzysz też bez Unity:
    python <repo gry>/python/scripts/replay.py view <plik .replay.jsonl.gz>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppo.config import resolve  # noqa: E402
from ppo.envs import make_env  # noqa: E402
from ppo.trainer import evaluate, load_checkpoint  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=None, help="pierwsze ziarno (domyślnie run.eval_seed)")
    ap.add_argument("--stochastic", action="store_true", help="losuj akcje z polityki zamiast argmax")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--replays", help="katalog na replaye wszystkich epizodów (gra Asteroids)")
    ap.add_argument("--watch", action="store_true", help="spowolnij grę do czasu rzeczywistego")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--json", help="zapisz wynik do pliku JSON")
    args = ap.parse_args(argv)

    agent, meta, _ = load_checkpoint(args.checkpoint)
    spec = resolve(meta["spec"])
    print(f"model: {args.checkpoint} | aktualizacja {meta['update']}, krok {meta['step']} | "
          f"parametrów {agent.n_params()}")
    env_kw = dict(spec["env_kw"])
    env_kw.pop("ports", None)
    if args.port is not None:
        env_kw["port"] = args.port
    seed = args.seed if args.seed is not None else spec["run"]["eval_seed"]

    if spec["env"] == "asteroids":
        env_kw.pop("replay_states", None)
        env = make_env("asteroids", env_kw, 0, replay_dir=args.replays,
                       replay_metadata={"checkpoint": str(args.checkpoint), "update": meta["update"],
                                        "global_step": meta["step"], "evaluation": True})
        if args.replays and env.recorder is not None:
            env.recorder.should_record = lambda ep: True
        if args.watch:
            env = _Throttle(env, env.base.step_seconds / max(1e-6, args.speed))
    else:
        env = make_env(spec["env"], env_kw)

    try:
        res = evaluate(agent, env, args.episodes, seed, deterministic=not args.stochastic,
                       rng=np.random.default_rng(seed))
    finally:
        env.close()
    rets = res.pop("eval_returns")
    print(f"zwrot: {res['eval_mean']:.2f} ± {res['eval_std']:.2f} (min {res['eval_min']:.2f}, "
          f"max {res['eval_max']:.2f}), średnio {res['eval_len']:.0f} kroków")
    for k, v in res.items():
        if k.startswith("eval_") and k not in ("eval_mean", "eval_std", "eval_min", "eval_max", "eval_len",
                                               "eval_replay"):
            print(f"  {k[5:]:18s} {v:.2f}")
    print("zwroty epizodów:", np.round(rets, 2).tolist())
    if args.json:
        Path(args.json).write_text(json.dumps(dict(res, returns=rets, checkpoint=str(args.checkpoint)),
                                              ensure_ascii=False, indent=2), encoding="utf-8")


class _Throttle:
    """Spowalnia kroki środowiska do czasu rzeczywistego (podgląd w oknie gry)."""

    def __init__(self, env, dt):
        self.env, self.dt, self.t = env, dt, 0.0

    def reset(self, **kw):
        self.t = time.perf_counter()
        return self.env.reset(**kw)

    def step(self, a):
        out = self.env.step(a)
        wait = self.t + self.dt - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        self.t = time.perf_counter()
        return out

    def record_next(self):
        self.env.record_next()

    def close(self):
        self.env.close()


if __name__ == "__main__":
    main()
