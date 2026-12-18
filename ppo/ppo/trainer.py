"""Pętla uczenia PPO (zbieranie rolloutu -> GAE -> K epok aktualizacji), ewaluacja i checkpointy.

Wynik train() to słownik zgodny z rl_deep.py (returns, ends, solved_step, logs, n_params, eval, policy),
więc działają te same podsumowania i wykresy. Dodatkowo, gdy podano run_dir, na dysk trafiają:
    spec.json         pełna specyfikacja (z wartościami domyślnymi) + ziarno
    progress.csv      jeden wiersz na aktualizację: krok, zwrot, KL, clipfrac, entropia, EV, straty, fps...
    episodes.csv      jeden wiersz na epizod uczenia: zwrot, długość, czas gry, zestrzelenia, ...
    eval.csv          wyniki ewaluacji (średnia / odchylenie zwrotu i statystyk gry)
    checkpoints/      upd000200.npz, last.npz, best.npz (najlepsza ewaluacja)
    replays/          replaye epizodów (gra Asteroids) - do obejrzenia: python -m scripts.replay ...
    summary.json      podsumowanie przebiegu
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .agent import PPOAgent
from .buffer import RolloutBuffer
from .config import resolve, to_json
from .envs import VecEnv, make_env
from .logger import CsvLog
from .normalization import RewardScaler

# statystyki gry zapisywane dla każdego epizodu (jeśli środowisko je podaje w info)
EPISODE_INFO_KEYS = ("episode_time", "died", "kills_asteroids", "kills_hunters", "asteroids_rammed",
                     "hits_taken", "damage_taken", "pickups_health", "pickups_weapon", "weapon_tier",
                     "shots_fired", "difficulty_stage", "hunters_spawned", "hunter_damage_dealt")


def curriculum_stage(curriculum, step: int):
    """(indeks, opcje gry) etapu curriculum dla danego kroku; (None, None) gdy brak curriculum."""
    if not curriculum:
        return None, None
    for i, st in enumerate(curriculum):
        until = st.get("until_step")
        if until is None or step < int(until):
            return i, dict(st.get("game_options") or {})
    return len(curriculum) - 1, dict(curriculum[-1].get("game_options") or {})


# ======================================================================= checkpointy
def save_checkpoint(path: str | Path, agent: PPOAgent, spec: dict, seed: int, update: int, step: int,
                    extra: dict | None = None, reward_scaler: RewardScaler | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    st = agent.state_dict()
    if reward_scaler is not None:
        st.update(reward_scaler.state_dict())
    meta = dict(spec=spec, seed=seed, update=update, step=step, obs_dim=agent.obs_dim,
                action_spec=agent.action_spec, extra=extra or {})
    st["__meta__"] = np.array(to_json(meta))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **st)
    tmp.replace(path)


def load_checkpoint(path: str | Path) -> tuple[PPOAgent, dict, dict]:
    """Zwraca (agent, meta, surowy stan). Agent ma wagi, stan optymalizatorów i normalizacji."""
    with np.load(path, allow_pickle=False) as z:
        st = {k: z[k] for k in z.files}
    meta = json.loads(str(st.pop("__meta__")))
    spec = resolve(meta["spec"])
    agent = PPOAgent(int(meta["obs_dim"]), meta["action_spec"], spec["cfg"], np.random.default_rng(0))
    agent.load_state_dict(st)
    return agent, meta, st


# ======================================================================= ewaluacja
def evaluate(agent: PPOAgent, env, n_episodes: int = 10, seed: int = 1000, deterministic: bool = True,
             record_first: bool = False, rng: np.random.Generator | None = None) -> dict:
    """Średni zwrot polityki w n_episodes epizodach o ziarnach seed, seed+1, ... (te same dla każdego modelu)."""
    rng = rng or np.random.default_rng(seed)
    rets, lens, stats = [], [], {k: [] for k in EPISODE_INFO_KEYS}
    replay_path = None
    for k in range(n_episodes):
        if record_first and k == 0 and hasattr(env, "record_next"):
            env.record_next()
        obs, _ = env.reset(seed=seed + k)
        ret, n, done, info = 0.0, 0, False, {}
        while not done:
            o = np.asarray(obs, dtype=np.float64)[None]
            a = agent.act_deterministic(o)[0] if deterministic else agent.act_stochastic(o, rng)[0]
            obs, r, term, trunc, info = env.step(a)
            ret += r
            n += 1
            done = term or trunc
        rets.append(ret)
        lens.append(n)
        for key in EPISODE_INFO_KEYS:
            if key in info:
                stats[key].append(float(info[key]))
        replay_path = replay_path or info.get("replay_path")
    out = dict(eval_mean=float(np.mean(rets)), eval_std=float(np.std(rets)), eval_min=float(np.min(rets)),
               eval_max=float(np.max(rets)), eval_len=float(np.mean(lens)))
    for key, vals in stats.items():
        if vals:
            out[f"eval_{key}"] = float(np.mean(vals))
    if replay_path:
        out["eval_replay"] = str(replay_path)
    out["eval_returns"] = [float(r) for r in rets]
    return out


# ======================================================================= uczenie
def steps_to_threshold(returns, ends, thr, window=20):
    if thr is None or len(returns) < window:
        return None
    r = np.asarray(returns, float)
    m = np.convolve(r, np.ones(window) / window, mode="valid")
    ok = np.flatnonzero(m >= thr)
    return int(ends[ok[0] + window - 1]) if len(ok) else None


def train(spec: dict, seed: int, steps: int, run_dir: str | Path | None = None, verbose: bool = True,
          resume: str | Path | None = None, init: str | Path | None = None, callback: Callable[[dict], bool | None] | None = None) -> dict:
    """Uczy PPO wg specyfikacji przez `steps` kroków środowiska (łącznie dla wszystkich środowisk).

    resume   - ścieżka checkpointu, od którego kontynuujemy (wagi, Adam, normalizacja, licznik kroków).
    init     - checkpoint z wagami startowymi (douczanie): tylko sieci i normalizacja obserwacji,
               a licznik kroków, harmonogramy lr/entropii i skala nagrody startują od zera.
    callback - wywoływany po każdej aktualizacji ze słownikiem logu; zwrot True przerywa uczenie.
    """
    spec = resolve(spec)
    cfg, runp = spec["cfg"], spec["run"]
    rng = np.random.default_rng(seed)
    n_envs = int(cfg["n_envs"])
    run_dir = Path(run_dir) if run_dir else None
    replay_dir = None
    if run_dir:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "spec.json").write_text(to_json(dict(spec=spec, seed=seed, steps=steps)), encoding="utf-8")
        if spec["env"] == "asteroids" and (runp["replay_every"] or runp["replay_eval"]):
            replay_dir = run_dir / "replays"
            spec["env_kw"].setdefault("replay_states", runp["replay_states"])

    state = dict(update=0, step=0)        # aktualny numer aktualizacji / kroku (do metadanych replayu)

    def replay_meta():
        return {"update": state["update"], "global_step": state["step"], "seed": seed,
                "run": str(run_dir.name) if run_dir else None}

    envs = VecEnv([make_env(spec["env"], spec["env_kw"], i, replay_dir=replay_dir, replay_metadata=replay_meta)
                   for i in range(n_envs)])
    agent = PPOAgent(envs.obs_dim, envs.action_spec, cfg, rng)
    rscale = RewardScaler(n_envs, cfg["gamma"], cfg["norm_reward"], cfg["reward_clip"])
    start_update = 0
    if init and not resume:
        _, imeta, ist = load_checkpoint(init)
        agent.load_state_dict(ist, load_optimizer=False)   # świeży Adam: nowa nagroda = nowy problem
        if run_dir:
            (run_dir / "init.json").write_text(to_json(dict(init=str(init), update=imeta.get("update"),
                                                            step=imeta.get("step"))), encoding="utf-8")
    if resume:
        _, meta, st = load_checkpoint(resume)
        agent.load_state_dict(st)
        rscale.load_state_dict(st)
        start_update, state["step"] = int(meta["update"]), int(meta["step"])
        rng = np.random.default_rng([seed, start_update])

    act_dim = agent.dist.act_dim
    buf = RolloutBuffer(cfg["n_steps"], n_envs, envs.obs_dim, act_dim)
    per_update = cfg["n_steps"] * n_envs
    n_updates = max(1, steps // per_update)

    keep = resume is not None
    plog = CsvLog(run_dir / "progress.csv" if run_dir else None, keep)
    elog = CsvLog(run_dir / "episodes.csv" if run_dir else None, keep)
    vlog = CsvLog(run_dir / "eval.csv" if run_dir else None, keep)

    returns = [float(r["ret"]) for r in elog.rows]          # po wznowieniu - historia z episodes.csv
    ends = [int(float(r["step"])) for r in elog.rows]
    logs, evals = [], []
    solved_step = None
    best_eval = -np.inf
    t0 = time.time()

    def new_seeds():
        return [int(s) for s in rng.integers(0, 2**31 - 1, size=n_envs)]

    def run_eval(upd: int) -> dict:
        nonlocal best_eval, obs
        if spec["env"] == "asteroids":
            ev_env = envs.envs[0]              # ta sama instancja gry; po ewaluacji resetujemy środowiska
        else:
            ev_env = make_env(spec["env"], spec["env_kw"])
        saved_opts = ev_env.get_game_options() if hasattr(ev_env, "get_game_options") else None
        if saved_opts is not None:
            ev_env.set_game_options(runp["eval_game_options"])   # ewaluacja na normalnych zasadach gry
        try:
            res = evaluate(agent, ev_env, runp["eval_episodes"], runp["eval_seed"], runp["eval_deterministic"],
                           record_first=runp["replay_eval"] and replay_dir is not None, rng=rng)
        finally:
            if saved_opts is not None:
                ev_env.set_game_options(saved_opts)
        res.update(update=upd, step=state["step"], time=time.time() - t0)
        vlog.write({k: v for k, v in res.items() if k != "eval_returns"})
        evals.append(res)
        if res["eval_mean"] > best_eval:
            best_eval = res["eval_mean"]
            if run_dir:
                save_checkpoint(run_dir / "checkpoints" / "best.npz", agent, spec, seed, upd, state["step"],
                            dict(eval_mean=best_eval), rscale)
        if verbose:
            print(f"    [ewaluacja] aktualizacja {upd}: zwrot {res['eval_mean']:.2f} ± {res['eval_std']:.2f}"
                  + (f", czas gry {res['eval_episode_time']:.1f} s" if "eval_episode_time" in res else ""))
        if spec["env"] == "asteroids":
            obs = envs.reset(new_seeds())      # ewaluacja przerwała epizody uczenia - zaczynamy nowe
            rscale.ret[:] = 0.0
        return res

    stage = None

    def apply_stage():
        nonlocal stage
        idx, opts = curriculum_stage(runp["curriculum"], state["step"])
        if idx is not None and idx != stage:
            stage = idx
            if hasattr(envs, "set_game_options"):
                envs.set_game_options(opts)
            if verbose:
                print(f"  [curriculum] etap {idx + 1}/{len(runp['curriculum'])} od kroku {state['step']}: "
                      f"{opts or 'normalne zasady gry'}")

    apply_stage()
    obs = envs.reset(new_seeds())
    stopped = False
    try:
        for upd in range(start_update, n_updates):
            state["update"] = upd + 1
            apply_stage()                      # nowe opcje działają od kolejnych resetów epizodów
            if cfg["anneal_lr"]:
                agent.set_lr(1.0 - upd / n_updates)      # liniowo do zera (po wznowieniu - od miejsca przerwania)
            ent_coef = cfg["ent_coef"]
            if cfg["ent_coef_end"] is not None:
                ent_coef = cfg["ent_coef_end"] + (cfg["ent_coef"] - cfg["ent_coef_end"]) * (1.0 - upd / n_updates)
            if runp["replay_every"] and replay_dir is not None and (upd + 1) % runp["replay_every"] == 0:
                envs.record_next()             # nagraj pierwszy epizod rozpoczęty w tym rolloucie

            # ---------------- zbieranie rolloutu (polityka stara) ----------------
            t_roll = time.time()
            buf.reset()
            for _ in range(cfg["n_steps"]):
                o_n = agent.normalize(obs, update=cfg["norm_obs"])
                a_store, a_env, lp, v = agent.act(o_n, rng)
                obs2, r, term, trunc, infos = envs.step(a_env)
                state["step"] += n_envs
                r = r * cfg["reward_scale"]
                r = rscale(r, term | trunc)
                for i, info in enumerate(infos):
                    if trunc[i] and not term[i]:   # przerwanie czasowe: bootstrap wartością stanu końcowego
                        r[i] += cfg["gamma"] * float(agent.value(agent.normalize(info["final_obs"][None]))[0])
                    if "episode" in info:
                        returns.append(info["episode"]["return"])
                        ends.append(state["step"])
                        row = dict(episode=len(returns), update=upd + 1, step=state["step"], env=i,
                                   ret=info["episode"]["return"], length=info["episode"]["length"],
                                   terminated=int(term[i]))
                        if stage is not None:
                            row["stage"] = stage + 1
                        row.update({k: info[k] for k in EPISODE_INFO_KEYS if k in info})
                        if "replay_path" in info:
                            row["replay"] = info["replay_path"]
                        elog.write(row)
                        if solved_step is None and runp["thr"] is not None:
                            solved_step = steps_to_threshold(returns, ends, runp["thr"], runp["window"])
                buf.add(o_n, a_store, lp, v, r, (term | trunc).astype(float))
                obs = obs2
            last_v = agent.value(agent.normalize(obs))
            buf.compute_gae(last_v, cfg["gamma"], cfg["gae_lambda"])
            t_upd = time.time()

            # ---------------- optymalizacja (K epok, minibatche) ----------------
            diag = agent.update(buf.flat(), rng, ent_coef)
            t_end = time.time()

            w = runp["window"]
            recent = returns[-w:] if returns else [float("nan")]
            log = dict(update=upd + 1, step=state["step"], time=t_end - t0,
                       ret=float(np.mean(returns[-10:])) if returns else float("nan"),
                       ret_window=float(np.mean(recent)), episodes=len(returns),
                       fps=per_update / max(1e-9, t_upd - t_roll), update_sec=t_end - t_upd,
                       lr=agent.opt_pi.lr, lr_value=agent.opt_v.lr, ent_coef=ent_coef,
                       reward_scale=rscale.scale, std=diag.pop("std", float("nan")))
            if stage is not None:
                log["stage"] = stage + 1
            log.update(diag)
            logs.append(log)
            plog.write(log)
            if verbose and ((upd + 1) % runp["log_every"] == 0 or upd == n_updates - 1):
                print(f"  upd {upd + 1:5d}/{n_updates} | krok {state['step']:8d} | zwrot(10) {log['ret']:8.2f} "
                      f"| KL {log['kl']:.4f} | clip {log['clipfrac']:.3f} | H {log['entropy']:.3f} "
                      f"| EV {log['ev']:+.2f} | {log['fps']:.0f} kr/s")

            u = upd + 1
            if run_dir and runp["checkpoint_every"] and u % runp["checkpoint_every"] == 0:
                name = f"upd{u:06d}.npz" if runp["keep_checkpoints"] else "last.npz"
                save_checkpoint(run_dir / "checkpoints" / name, agent, spec, seed, u, state["step"],
                                reward_scaler=rscale)
            if runp["eval_every"] and u % runp["eval_every"] == 0 and u != n_updates:
                run_eval(u)
            if callback is not None and callback(log):
                stopped = True
                break
            if runp["stop_when_solved"] and solved_step is not None:
                stopped = True
                break

        final_update = state["update"]
        final_eval = run_eval(final_update) if runp["eval_episodes"] > 0 else {}
        if run_dir:
            save_checkpoint(run_dir / "checkpoints" / "last.npz", agent, spec, seed, final_update, state["step"],
                            reward_scaler=rscale)
    finally:
        envs.close()

    w = runp["window"]
    result = dict(returns=np.array(returns), ends=np.array(ends), solved_step=solved_step, logs=logs,
                  evals=evals, n_params=agent.n_params(), seed=seed,
                  eval=final_eval.get("eval_mean", float("nan")), eval_std=final_eval.get("eval_std", float("nan")),
                  final=float(np.mean(returns[-w:])) if returns else float("nan"),
                  steps=state["step"], updates=state["update"], stopped_early=stopped,
                  wall_time=time.time() - t0, run_dir=str(run_dir) if run_dir else None, agent=agent,
                  best_eval=float(best_eval) if np.isfinite(best_eval) else None, final_eval=dict(final_eval))
    result["policy"] = lambda o: agent.act_deterministic(np.asarray(o, dtype=np.float64)[None])[0]
    if run_dir:
        summ = {k: v for k, v in result.items() if k not in ("returns", "ends", "logs", "evals", "policy", "agent")}
        (run_dir / "summary.json").write_text(to_json(summ), encoding="utf-8")
    return result
