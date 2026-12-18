# -*- coding: utf-8 -*-
"""
eksperyment.py - eksperymenty PPO na grze Asteroids RL (konwencja lab_ppo.py z laboratorium).

Zmieniamy TYLKO wartości w sekcjach 1 i 2. Sekcja 3 uruchamia eksperyment.
Uruchomienie:  python eksperyment.py          (gra Unity musi działać: Play Mode albo build, port 5005)
Wyniki:        wyniki/<EXPERIMENT>/<wariant>/seed<k>/  (CSV, checkpointy, replaye) + wykresy *.png
Przerwany eksperyment można uruchomić ponownie - zakończone przebiegi są wczytywane z dysku.
"""
from ppo import config as C
from ppo import experiments as X
from ppo import plots as P

# =====================================================================
# 1. SPECYFIKACJA EKSPERYMENTU  (tu eksperymentujemy)
# =====================================================================
# env    : "asteroids" (gra Unity)  |  "cartpole" | "ballbeam" | "mountaincar" (szybki test poprawności PPO)
# env_kw : parametry środowiska; asteroids: port (lub ports=[5005, 5006, ...] dla n_envs > 1), frame_skip,
#          dt, max_episode_seconds, action_mode ("multidiscrete" | "continuous"), reward_weights, executable
# cfg    : parametry PPO (pominięte klucze = C.PPO_DEFAULTS, opis w ppo/config.py i README)
# run    : ewaluacja / checkpointy / replaye (pominięte klucze = C.RUN_DEFAULTS)
BASE = dict(
    algo="ppo",
    env="asteroids",
    env_kw=dict(port=5005, frame_skip=4, max_episode_seconds=300.0),
    cfg=dict(
        hidden=[64, 64], lr=3e-4, lr_value=1e-3, gamma=0.99, gae_lambda=0.95,
        n_steps=2048, n_epochs=10, minibatch=64, clip_eps=0.2, ent_coef=0.01,
    ),
    run=dict(
        eval_every=10,          # ewaluacja co 10 aktualizacji
        eval_episodes=5,        # epizody ewaluacji (ziarna 1000..1004 - te same dla wszystkich wariantów)
        checkpoint_every=25,    # checkpoint co 25 aktualizacji
        replay_every=25,        # replay epizodu uczenia co 25 aktualizacji (+ replay każdej ewaluacji)
    ),
)

STEPS = 300_000                # budżet: liczba kroków środowiska w jednym uczeniu (1 krok = 0,08 s gry)
SEEDS = [0, 1, 2]              # ziarna generatora = niezależne powtórzenia (do sprawozdania zalecane 5)
THR = None                     # próg "rozwiązania" (średnia z 20 ost. epizodów); None = brak progu
EXPERIMENT = "ppo_baza"        # nazwa katalogu wyników: wyniki/<EXPERIMENT>/

# =====================================================================
# 2. TRYB PRACY
# =====================================================================
MODE = "single"                # "single" | "compare" | "sweep" | "grid"

# --- "compare" (oraz "grid"): warianty nadpisujące BASE
COMPARE = {
    "clip 0.2 (baza)": dict(),
    "clip 0.1": dict(cfg=dict(clip_eps=0.1)),
    "bez obcinania": dict(cfg=dict(clip_eps=None)),
}

# --- "sweep": przegląd jednego parametru BASE; param np. "cfg.lr", "cfg.gae_lambda", "env_kw.frame_skip"
SWEEP = dict(param="cfg.gae_lambda", values=[0.0, 0.5, 0.9, 0.95, 1.0])

# --- "grid": każdy wariant z COMPARE x każda wartość parametru
GRID = dict(param="cfg.n_epochs", values=[3, 10, 30])

# =====================================================================
# 3. URUCHOMIENIE (nie zmieniamy)
# =====================================================================
if __name__ == "__main__":
    BASE.setdefault("run", {})["thr"] = THR
    out = f"wyniki/{EXPERIMENT}"
    print("tryb:", MODE, "| środowisko:", BASE["env"], "| budżet:", STEPS, "kroków | powtórzeń:", len(SEEDS),
          "| wyniki:", out)
    env = BASE["env"]

    if MODE == "single":
        results, summ = X.compare_specs(BASE, {"PPO": {}}, SEEDS, STEPS, out)
    elif MODE in ("compare", "sweep"):
        variants = X.sweep_variants(SWEEP["param"], SWEEP["values"]) if MODE == "sweep" else COMPARE
        results, summ = X.compare_specs(BASE, variants, SEEDS, STEPS, out)
    elif MODE == "grid":
        table, results = X.grid_specs(BASE, COMPARE, GRID["param"], GRID["values"], SEEDS, STEPS, out)
        P.save(P.plot_grid(table, GRID["values"], GRID["param"], "final_mean", "final_std", "zwrot końcowy",
                           "zwrot końcowy w funkcji " + GRID["param"]), f"{out}/grid_final.png")
        P.save(P.plot_grid(table, GRID["values"], GRID["param"], "eval_mean", "eval_std", "zwrot ewaluacji",
                           "ewaluacja w funkcji " + GRID["param"]), f"{out}/grid_eval.png")
        summ = None
    else:
        raise ValueError("MODE: single | compare | sweep | grid")

    P.save(P.plot_curves(results, STEPS, THR, f"{MODE}: {env}"), f"{out}/curves.png")
    P.save(P.plot_ppo_diag(results, "PPO: diagnostyka"), f"{out}/ppo_diag.png")
    P.save(P.plot_eval(results, title="ewaluacja okresowa (polityka zachłanna)"), f"{out}/eval.png")
    if summ and len(summ) > 1:
        P.save(P.plot_bars(summ, title="zwrot ewaluacji (średnia ± σ po ziarnach)"), f"{out}/bars.png")
    print("gotowe; tabela wyników:", f"{out}/summary.csv")
