"""Przykład nagrywania replayów w pętli 'treningowej' (tu zamiast PPO gra agent heurystyczny).

    python scripts/record_demo.py --epochs 6 --record-every 2 --out replays

W prawdziwym treningu wystarczy owinąć środowisko w ReplayRecorder i przekazać numer epoki
w metadanych - np. nagrywać pierwszy epizod co 50 epok:

    epoch = 0
    env = ReplayRecorder(AsteroidsEnv(), "replays",
                         should_record=lambda ep: False,          # domyślnie nic
                         metadata=lambda: {"epoch": epoch, "agent": "ppo"})
    for epoch in range(n_epochs):
        if epoch % 50 == 0:
            env.record_next()                                     # nagraj najbliższy epizod
        ... zbieranie trajektorii przez env.step(...) jak zwykle ...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asteroids_rl import AsteroidsEnv, HeuristicAgent  # noqa: E402
from asteroids_rl.replay import ReplayRecorder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--record-every", type=int, default=2, help="nagraj epizod co N epok")
    ap.add_argument("--no-states", action="store_true", help="zapisuj tylko akcje (mniejsze pliki)")
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "replays"))
    args = ap.parse_args()

    epoch = 0
    base = AsteroidsEnv(port=args.port, max_episode_seconds=args.max_seconds)
    env = ReplayRecorder(base, args.out, should_record=lambda ep: False, save_states=not args.no_states,
                         metadata=lambda: {"epoch": epoch, "agent": "heuristic"})
    agent = HeuristicAgent(base.layout)
    try:
        for epoch in range(args.epochs):
            if epoch % args.record_every == 0:
                env.record_next()
            # ziarno tylko raz - kolejne epizody dostają ziarna z generatora env (powtarzalna seria)
            obs, info = env.reset(seed=args.seed if epoch == 0 else None)
            done = False
            while not done:
                obs, r, term, trunc, info = env.step(agent.act(obs, info))
                done = term or trunc
            saved = info.get("replay_path")
            print(f"epoka {epoch}: czas {info['episode_time']:.1f}s zwrot {info['episode_return']:.2f}"
                  + (f"  -> {saved}" if saved else ""))
    finally:
        env.close()


if __name__ == "__main__":
    main()
