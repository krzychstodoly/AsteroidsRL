"""Parametry PPO i specyfikacja eksperymentu (konwencja z laboratorium: rl_deep.py / lab_ppo.py).

Specyfikacja eksperymentu to słownik:
    dict(algo="ppo", env="asteroids", env_kw=dict(...), cfg=dict(...), run=dict(...))
  env_kw - parametry środowiska (patrz ppo/envs.py),
  cfg    - parametry algorytmu (pominięte klucze mają wartości z PPO_DEFAULTS),
  run    - parametry przebiegu: ewaluacja, checkpointy, replaye (pominięte - RUN_DEFAULTS).
Nazwa parametru w przeglądach (sweep/grid) to ścieżka "cfg.lr", "env_kw.frame_skip", "run.eval_every".
"""

from __future__ import annotations

import copy
import json
from typing import Any

# --------------------------------------------------------------------- parametry algorytmu
PPO_DEFAULTS: dict[str, Any] = dict(
    # --- jak w rl_deep.py (Tabela 6 ćwiczenia)
    hidden=[64, 64],          # warstwy ukryte sieci polityki i krytyka
    lr=3e-4,                  # współczynnik uczenia polityki (Adam)
    lr_value=1e-3,            # współczynnik uczenia krytyka (Adam)
    gamma=0.99,               # dyskontowanie
    gae_lambda=0.95,          # lambda w GAE
    n_steps=1024,             # długość rolloutu NA JEDNO środowisko (razem n_steps * n_envs próbek)
    n_epochs=10,              # liczba epok po zebranych danych
    minibatch=64,             # rozmiar minibatcha
    clip_eps=0.2,             # epsilon obcinania; None = brak obcinania
    ent_coef=0.0,             # waga bonusu entropii c_e
    norm_adv=True,            # normalizacja przewag w rolloucie
    target_kl=None,           # przerwij epoki, gdy KL > 1.5 * target_kl
    init_log_std=-0.5,        # (akcje ciągłe) początkowe log sigma
    grad_clip=0.5,            # obcinanie normy gradientu; None = brak
    anneal_lr=True,           # liniowy spadek lr i lr_value do zera
    # --- rozszerzenia (domyślnie zachowanie jak w rl_deep.py)
    activation="tanh",        # aktywacja warstw ukrytych: "tanh" | "relu"
    hidden_value=None,        # osobna architektura krytyka (None = jak hidden)
    pi_out_gain=0.01,         # skala inicjalizacji ostatniej warstwy polityki (mała = polityka bliska jednostajnej)
    ent_coef_end=None,        # jeśli podane: ent_coef maleje liniowo do tej wartości
    vf_clip=None,             # obcinanie zmiany V względem starej wartości (jak w PPO2); None = brak
    norm_obs=False,           # bieżąca normalizacja obserwacji (gra już normalizuje obserwacje)
    obs_clip=10.0,
    norm_reward=False,        # skalowanie nagród przez odchylenie zdyskontowanego zwrotu
    reward_clip=10.0,
    reward_scale=1.0,         # stały mnożnik nagród (przed ewentualnym norm_reward)
    n_envs=1,                 # liczba równoległych środowisk (dla gry: instancji Unity)
)

# --------------------------------------------------------------------- parametry przebiegu
RUN_DEFAULTS: dict[str, Any] = dict(
    thr=None,                 # próg "zadanie rozwiązane" (średnia z `window` ostatnich epizodów)
    window=20,                # okno średniej ruchomej (jak w ćwiczeniu: 20 ostatnich epizodów)
    stop_when_solved=False,   # zakończ uczenie po osiągnięciu progu
    eval_every=0,             # ewaluacja co tyle aktualizacji (0 = tylko na końcu)
    eval_episodes=10,         # liczba epizodów ewaluacji (jak w ćwiczeniu: 10)
    eval_seed=1000,           # ziarno ewaluacji: epizody eval_seed, eval_seed+1, ... (te same dla wszystkich)
    eval_deterministic=True,  # True: polityka "zachłanna" (argmax); False: losowanie z polityki
    checkpoint_every=0,       # zapis checkpointu co tyle aktualizacji (0 = tylko końcowy)
    keep_checkpoints=True,    # False: tylko ostatni i najlepszy
    replay_every=0,           # zapis replayu (pierwszy epizod po aktualizacji) co tyle aktualizacji (0 = wył.)
    replay_eval=True,         # zapisuj replay pierwszego epizodu każdej ewaluacji
    replay_states=True,       # zapisuj stany świata w replayu (do podglądu bez Unity)
    log_every=1,              # wypis na konsolę co tyle aktualizacji
    # --- curriculum (tylko gra): etapy z opcjami gry, np. łatwiejszy łowca na początku
    #     [{"until_step": 3000000, "game_options": {"hunter_first_spawn": 3, "hunter_health_scale": 0.3}},
    #      {"until_step": null, "game_options": {}}]   (null = do końca; {} = normalne zasady gry)
    curriculum=None,
    eval_game_options=None,   # opcje gry w ewaluacji (None = normalne zasady, niezależnie od etapu)
)

SPEC_KEYS = ("algo", "env", "env_kw", "cfg", "run")
DICT_KEYS = ("env_kw", "cfg", "run")


def merge_spec(base: dict, over: dict) -> dict:
    """Kopia 'base' z nadpisaniami z 'over'; słowniki env_kw, cfg, run łączą się klucz po kluczu."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k in DICT_KEYS:
            out.setdefault(k, {}).update(copy.deepcopy(v))
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_path(spec: dict, path: str, value) -> dict:
    """path: 'cfg.lr', 'env_kw.frame_skip', 'run.eval_every' lub klucz główny. Zwraca nową specyfikację."""
    new = merge_spec(spec, {})
    if "." in path:
        a, b = path.split(".", 1)
        if a not in DICT_KEYS:
            raise KeyError(f"nieznana sekcja {a!r} w ścieżce {path!r} (env_kw | cfg | run)")
        new.setdefault(a, {})[b] = value
    else:
        new[path] = value
    return new


def get_path(spec: dict, path: str, default=None):
    if "." in path:
        a, b = path.split(".", 1)
        return spec.get(a, {}).get(b, default)
    return spec.get(path, default)


def resolve(spec: dict) -> dict:
    """Pełna specyfikacja z uzupełnionymi wartościami domyślnymi; sprawdza literówki w kluczach."""
    algo = spec.get("algo", "ppo")
    if algo != "ppo":
        raise ValueError(f"ten projekt implementuje tylko PPO (algo={algo!r})")
    unknown = set(spec) - set(SPEC_KEYS) - {"name"}
    if unknown:
        raise KeyError(f"nieznane klucze specyfikacji: {sorted(unknown)}")
    cfg = dict(PPO_DEFAULTS)
    bad = set(spec.get("cfg", {})) - set(PPO_DEFAULTS)
    if bad:
        raise KeyError(f"nieznane parametry cfg: {sorted(bad)} (dostępne: {sorted(PPO_DEFAULTS)})")
    cfg.update(spec.get("cfg", {}))
    run = dict(RUN_DEFAULTS)
    bad = set(spec.get("run", {})) - set(RUN_DEFAULTS)
    if bad:
        raise KeyError(f"nieznane parametry run: {sorted(bad)} (dostępne: {sorted(RUN_DEFAULTS)})")
    run.update(spec.get("run", {}))
    return dict(algo="ppo", env=spec.get("env", "asteroids"), env_kw=dict(spec.get("env_kw", {})),
                cfg=cfg, run=run)


def diff_from_defaults(spec: dict) -> dict:
    """Tylko parametry różne od domyślnych (do krótkich opisów wariantów)."""
    full = resolve(spec)
    out = {}
    for k, v in full["cfg"].items():
        if PPO_DEFAULTS.get(k) != v:
            out[f"cfg.{k}"] = v
    for k, v in full["env_kw"].items():
        out[f"env_kw.{k}"] = v
    return out


def to_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)
