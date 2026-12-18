"""Ewaluacja agentów bazowych na tych samych ziarnach. Wyniki: results/baselines.csv + podsumowanie.

    python scripts/run_baselines.py --episodes 10 --agents random,thrust_shoot,idle,heuristic,unity_heuristic

Każdy agent gra epizody z ziarnami seed, seed+1, ... (te same dla wszystkich -> uczciwe porównanie).
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asteroids_rl import (AsteroidsEnv, ConstantAgent, HeuristicAgent, RandomAgent,  # noqa: E402
                          UnityAutopilot)

STAT_KEYS = ["episode_time", "episode_return", "died", "kills_asteroids", "kills_hunters",
             "damage_taken", "hits_taken", "pickups_health", "pickups_weapon", "weapon_upgrades",
             "weapon_downgrades", "weapon_tier", "shots_fired", "episode_steps"]


def make_agent(name: str, env: AsteroidsEnv):
    if name == "random":
        return RandomAgent(seed=0)
    if name == "idle":
        return ConstantAgent((1, 1, 0), "idle")
    if name == "thrust_shoot":
        return ConstantAgent((1, 2, 1), "thrust_shoot")
    if name == "spin_shoot":
        return ConstantAgent((2, 1, 1), "spin_shoot")
    if name == "heuristic":
        return HeuristicAgent(env.layout)
    if name.startswith("unity_"):
        strategy = {"unity_heuristic": "Heuristic"}.get(name, name[len("unity_"):])
        return UnityAutopilot(strategy)
    raise ValueError(f"Nieznany agent: {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max-seconds", type=float, default=300.0)
    ap.add_argument("--agents", default="random,idle,thrust_shoot,heuristic,unity_heuristic")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "results" / "baselines.csv"))
    args = ap.parse_args()

    env = AsteroidsEnv(port=args.port, max_episode_seconds=args.max_seconds)
    rows = []
    try:
        for agent_name in args.agents.split(","):
            agent = make_agent(agent_name.strip(), env)
            for ep in range(args.episodes):
                seed = args.seed + ep
                agent.reset(seed)
                options = {"autopilot": agent.strategy} if isinstance(agent, UnityAutopilot) else None
                obs, info = env.reset(seed=seed, options=options)
                term = trunc = False
                t0 = time.perf_counter()
                while not (term or trunc):
                    obs, r, term, trunc, info = env.step(agent.act(obs, info))
                row = {"agent": agent.name, "seed": seed, "truncated": trunc,
                       **{k: info[k] for k in STAT_KEYS}}
                row.update({f"r_{k}": v for k, v in info["episode_reward_components"].items()})
                rows.append(row)
                print(f"{agent.name:16s} seed={seed}  czas={info['episode_time']:6.1f}s  "
                      f"zwrot={info['episode_return']:7.2f}  asteroidy={info['kills_asteroids']:3d}  "
                      f"łowcy={info['kills_hunters']}  tier={info['weapon_tier']}  "
                      f"({time.perf_counter() - t0:.1f}s)")
    finally:
        env.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nZapisano {len(rows)} epizodów do {out}\n")

    print(f"{'agent':16s} {'czas przeżycia [s]':>20s} {'zwrot':>16s} {'asteroidy':>10s} {'łowcy':>7s}")
    for name in dict.fromkeys(r["agent"] for r in rows):
        sub = [r for r in rows if r["agent"] == name]

        def ms(key):
            v = [float(r[key]) for r in sub]
            return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)

        t, ts = ms("episode_time")
        g, gs = ms("episode_return")
        k, _ = ms("kills_asteroids")
        h, _ = ms("kills_hunters")
        print(f"{name:16s} {t:12.1f} ± {ts:5.1f} {g:9.2f} ± {gs:5.2f} {k:10.1f} {h:7.2f}")


if __name__ == "__main__":
    main()
