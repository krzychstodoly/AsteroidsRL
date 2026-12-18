# AsteroidsPPO — PPO od zera (NumPy) dla gry Asteroids RL

Ten projekt to implementacja algorytmu **PPO (Proximal Policy Optimization)** napisana w samym NumPy, z ręczną propagacją wsteczną i optymalizatorem Adam. Projekt powstał na przedmiot „Uczenie się ze wzmocnieniem” (WEiI PRz).

Implementacja opiera się na kodzie z laboratorium „Algorytmy DQN i PPO” (`rl_deep.py`, `lab_ppo.py`) i zachowuje jego semantykę:
- osobne sieci aktora i krytyka;
- GAE;
- obcięty cel zastępczy;
- bootstrap przy przerwaniu czasowym;
- diagnostyka KL, clipfrac, entropii i EV.

Implementacja jest rozszerzona o elementy potrzebne do uczenia na grze Unity:
- akcje złożone `MultiDiscrete([3,3,2])`;
- kilka instancji gry równolegle;
- checkpointy, ewaluacja i replaye;
- eksperymenty, które można wznawiać po przerwaniu.

Gra i most do Pythona są w sąsiednim katalogu `../game` (pakiet `asteroids_rl`).

## Instalacja

```powershell
cd ppo
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` instaluje pakiet gry w trybie edytowalnym (`-e ../game/python`).

Testy na środowiskach z laboratorium (CartPole, BallBeam, MountainCar) wymagają pliku `lab/rl_deep.py`, czyli lokalnej kopii materiałów z zajęć. Plik jest w `.gitignore`, bo nie jest naszym kodem.

## Szybki start

Przed uruchomieniem włącz grę: Play Mode w Unity albo build z `-rlPort 5005`.

```powershell
# testy poprawności (gradienty, GAE, checkpoint, uczenie CartPole) - bez gry, ~15 s
.\.venv\Scripts\python.exe tests\test_ppo.py

# pojedyncze uczenie na grze
.\.venv\Scripts\python.exe -m scripts.train --config configs/asteroids_base.json --steps 300000 --seed 0

# eksperymenty (single / compare / sweep / grid) - jak lab_ppo.py: zmieniamy sekcje 1 i 2 pliku
.\.venv\Scripts\python.exe eksperyment.py

# ewaluacja zapisanego modelu (+ replaye wszystkich epizodów)
.\.venv\Scripts\python.exe -m scripts.evaluate wyniki\ppo_baza\PPO\seed0\checkpoints\best.npz --episodes 20 --replays wyniki\ogladanie
```

## Struktura

| Ścieżka | Zawartość |
|---|---|
| `ppo/nn.py` | MLP (tanh/relu) z ręcznym `backward`, Adam z obcinaniem normy gradientu, zapis/odczyt stanu |
| `ppo/distributions.py` | `MultiCategorical`: jedna głowica softmax na wymiar akcji; log π i entropia to sumy po głowicach. `DiagGaussian`: akcje ciągłe |
| `ppo/buffer.py` | bufor rolloutu `[n_steps, n_envs]` i GAE |
| `ppo/agent.py` | aktor i krytyk, aktualizacja PPO (wzory 9–10 z ćwiczenia), diagnostyka |
| `ppo/normalization.py` | opcjonalna bieżąca normalizacja obserwacji i skalowanie nagród |
| `ppo/envs.py` | gra Asteroids (opcjonalnie z `ReplayRecorder`), środowiska z laboratorium, `VecEnv` (wątki) |
| `ppo/trainer.py` | pętla uczenia, ewaluacja, checkpointy, CSV, wznawianie |
| `ppo/experiments.py` | ziarna, `compare` / `sweep` / `grid`, podsumowania, wczytywanie zakończonych przebiegów |
| `ppo/plots.py` | krzywe uczenia, diagnostyka PPO, ewaluacje, słupki, siatka |
| `eksperyment.py` | skrypt w stylu `lab_ppo.py`: BASE, STEPS, SEEDS, MODE, COMPARE, SWEEP, GRID |
| `scripts/train.py`, `scripts/evaluate.py` | wiersz poleceń |
| `configs/*.json` | gotowe specyfikacje: gra (1 instancja i 4 instancje), CartPole |
| `tests/test_ppo.py` | testy poprawności |

## Specyfikacja eksperymentu

Specyfikacja ma tę samą konwencję co w laboratorium:

```python
spec = dict(algo="ppo", env="asteroids",
            env_kw=dict(port=5005, frame_skip=4, max_episode_seconds=300.0),
            cfg=dict(lr=3e-4, n_steps=2048, ent_coef=0.01),     # pominięte = ppo.config.PPO_DEFAULTS
            run=dict(eval_every=10, checkpoint_every=25, replay_every=25))   # pominięte = RUN_DEFAULTS
```

W `sweep` i `grid` parametr podaje się jako ścieżkę: `"cfg.gae_lambda"`, `"env_kw.frame_skip"`, `"run.eval_episodes"`. W CLI te same ścieżki przekazuje się przez `--set cfg.lr=1e-4`. Literówka w nazwie parametru kończy się błędem, a nie cichym zignorowaniem.

### Parametry PPO (`cfg`)

Wartości domyślne są takie jak w `rl_deep.py` (Tabela 6 ćwiczenia).

| Parametr | Domyślnie | Znaczenie |
|---|---|---|
| `hidden` | [64, 64] | warstwy ukryte aktora i krytyka |
| `lr`, `lr_value` | 3e-4, 1e-3 | Adam aktora i krytyka |
| `anneal_lr` | True | liniowy spadek lr do zera |
| `gamma`, `gae_lambda` | 0,99; 0,95 | dyskontowanie i λ w GAE |
| `n_steps` | 1024 | kroki rolloutu **na jedno środowisko** (próbek: `n_steps·n_envs`) |
| `n_epochs`, `minibatch` | 10; 64 | epoki na rollout i rozmiar minibatcha |
| `clip_eps` | 0,2 | ε obcinania; `None` = brak obcinania |
| `ent_coef` | 0,0 | bonus entropii. Opcjonalnie `ent_coef_end` daje liniowy spadek do tej wartości |
| `norm_adv` | True | normalizacja przewag |
| `target_kl` | None | przerwanie epok, gdy KL > 1,5·target_kl |
| `grad_clip` | 0,5 | obcinanie normy gradientu |
| `init_log_std` | −0,5 | dotyczy tylko akcji ciągłych |

Rozszerzenia (domyślnie wyłączone, więc zachowanie jest takie jak w laboratorium):

| Parametr | Znaczenie |
|---|---|
| `activation` | aktywacja warstw ukrytych |
| `hidden_value` | osobna architektura krytyka |
| `pi_out_gain` | inicjalizacja wyjścia polityki |
| `vf_clip` | obcinanie zmiany V |
| `norm_obs`, `norm_reward`, `reward_scale` | normalizacja i skalowanie wejść oraz nagród |
| `n_envs` | liczba instancji gry |

### Parametry przebiegu (`run`)

| Parametr | Domyślnie | Znaczenie |
|---|---|---|
| `thr`, `window` | None, 20 | próg „rozwiązania” (średnia z `window` ostatnich epizodów) do „kroków do progu” |
| `eval_every` | 0 | ewaluacja co N aktualizacji (0 = tylko na końcu) |
| `eval_episodes` | 10 | liczba epizodów ewaluacji |
| `eval_seed` | 1000 | ziarna ewaluacji to `eval_seed + k`, te same dla każdego modelu |
| `eval_deterministic` | True | polityka zachłanna (argmax) |
| `checkpoint_every` | 0 | checkpoint co N aktualizacji; zawsze zapisywane są `last.npz` i `best.npz` (najlepsza ewaluacja) |
| `replay_every` | 0 | replay pierwszego epizodu uczenia co N aktualizacji |
| `replay_eval` | True | replay pierwszego epizodu każdej ewaluacji |

## Wyniki na dysku

```
wyniki/<EXPERIMENT>/
  summary.csv / summary.json         tabela wariantów: zwrot końcowy, ewaluacja ± σ, kroki do progu, czas gry...
  curves.png, ppo_diag.png, eval.png, bars.png
  <wariant>/variant.json             nadpisania i pełna specyfikacja
  <wariant>/seed<k>/
    spec.json, summary.json
    progress.csv     jeden wiersz na aktualizację: step, ret, kl, clipfrac, entropy (też per głowica), ev,
                     vloss, ploss, grad_norm, lr, fps...
    episodes.csv     jeden wiersz na epizod: zwrot, długość, czas gry, zestrzelenia, obrażenia, ścieżka replayu
    eval.csv         ewaluacje okresowe
    checkpoints/     upd000025.npz ..., last.npz, best.npz
    replays/         *.replay.jsonl.gz (metadane: update, global_step, seed)
```

Eksperyment ponowiony z tą samą nazwą wczytuje zakończone przebiegi (te, które mają `summary.json`). Przerwane uczenie można kontynuować:

```powershell
.\.venv\Scripts\python.exe -m scripts.train --resume <katalog>\checkpoints\last.npz --steps <nowy budżet>
```

Replay z np. 200. aktualizacji można obejrzeć bez Unity albo odtworzyć w grze:

```powershell
cd ..\game
python\.venv\Scripts\python.exe python\scripts\replay.py view <plik .replay.jsonl.gz>
python\.venv\Scripts\python.exe python\scripts\replay.py unity <plik> --speed 1
```

## Szybkość i równoległość

Jedna instancja gry daje około 100 kroków na sekundę (1 krok to 0,08 s gry). 300 000 kroków to więc około 50 minut na jedno ziarno.

Szybciej działa kilka buildów gry na różnych portach, sterowanych przez `cfg.n_envs` i `env_kw.ports`, na przykład `configs/asteroids_4envs.json`:

```powershell
# 4 instancje (build headless), każda na swoim porcie
foreach ($p in 5005..5008) { Start-Process .\Build\Asteroids.exe "-batchmode -nographics -rlPort $p" }
```

Ewaluacja w trakcie uczenia korzysta z pierwszej instancji. Epizody uczenia przerwane przez ewaluację są porzucane, a środowiska startują od nowa z nowymi ziarnami.

## Poprawność

`tests/test_ppo.py` sprawdza:
- gradienty liczone ręcznie (MLP, obie polityki, strata PPO z obcięciem i entropią) względem różnic skończonych;
- GAE dla λ = 0 i λ = 1;
- checkpointy;
- uczenie CartPole.

Porównanie z `rl_deep.py` na CartPole (3 ziarna, 40 000 kroków, kroki do progu 195):

| Wariant | ten projekt | `rl_deep.py` | wartość z ćwiczenia (5 ziaren) |
|---|---|---|---|
| clip 0.2 | 9 084 ± 854 | 9 600 ± 1 468 | 9 404 ± 1 163 |
| clip 0.05 | 20 987 ± 1 812 | 21 269 ± 3 027 | 20 377 ± 2 640 |
