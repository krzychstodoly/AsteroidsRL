# Asteroids RL – środowisko Unity dla uczenia ze wzmocnieniem

Projekt na przedmiot *Uczenie się ze wzmocnieniem* (WEiI PRz, 2026/2027).
Gra 2D w Unity (statek kontra asteroidy, strzelające asteroidy i ścigający „łowcy”, rosnąca trudność,
bronie do zebrania), wystawiona jako środowisko w standardzie Gymnasium przez most TCP do Pythona.
Celem agenta (PPO, implementacja własna – w przygotowaniu) jest jak najdłuższe przeżycie.

Szczegółowy opis (MDP, obserwacja, akcje, nagroda, protokół): `report/raport.tex`.

## Struktura

```
Assets/_Scripts/RLPlayer/   most RL po stronie gry (PythonBridge, ObservationCollector, RewardTracker, ...)
Assets/Scenes/Level1.unity  scena gry z obiektem RLBridge
python/asteroids_rl/        pakiet Pythona: środowisko Gymnasium, połączenie TCP, agenci bazowi
python/scripts/             check_env.py (testy), run_baselines.py (ewaluacja baseline'ów),
                            replay.py (podgląd/odtwarzanie zapisów), replay_gui.py (okno przeglądarki
                            replayów), record_demo.py (przykład nagrywania)
Replaye.bat                 uruchamia okienkową przeglądarkę replayów (dwuklik)
replays/                    zapisy przebiegu gry (*.replay.jsonl.gz)
results/                    wyniki (CSV)
report/                     raport LaTeX
```

## Uruchomienie

Wymagania: Unity 6 (6000.5), Python ≥ 3.10.

```powershell
python -m venv python\.venv
python\.venv\Scripts\activate
pip install -r python\requirements.txt
```

1. Otwórz projekt w Unity, scenę `Assets/Scenes/Level1.unity` i wciśnij **Play**
   (konsola: `PythonBridge: nasłuchuje na 127.0.0.1:5005`).
2. Test środowiska:
   ```powershell
   python python\scripts\check_env.py
   ```
3. Agenci bazowi (wyniki w `results/baselines.csv`):
   ```powershell
   python python\scripts\run_baselines.py --episodes 10
   ```

## Użycie w kodzie

```python
from asteroids_rl import AsteroidsEnv

env = AsteroidsEnv(port=5005, frame_skip=4, max_episode_seconds=300)
obs, info = env.reset(seed=0)          # obs: float32[182]
done = False
while not done:
    action = env.action_space.sample() # MultiDiscrete([3, 3, 2]) = [obrót, ciąg, strzał]
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
env.close()
```

| Element | Opis |
|---|---|
| Obserwacja | 182 × float32, egocentryczna: statek (9), 8 asteroid × 10, 8 pocisków wroga × 6, 3 łowców × 8, 3 pickupy × 7; `env.layout.split(obs)` dzieli wektor na części |
| Akcja | `MultiDiscrete([3,3,2])`: obrót lewo/brak/prawo, hamulec/dryf/ciąg, strzał; opcjonalnie `Discrete(18)` (`FlatDiscreteActions`) lub ciągła (`action_mode="continuous"`) |
| Krok | 4 klatki × 0,02 s = 0,08 s czasu gry; symulacja krokowa (gra czeka na agenta) |
| Nagroda | zestrzelenia (3/2/1, łowca 10), −0,05/HP obrażeń, +0,02/HP leczenia, −10 śmierć, ±1/−1,5 za poziom broni, +0,01/s; wagi zmienialne `reset(options={"reward_weights": {...}})`, składowe w `info["reward_components"]` |
| Koniec | `terminated` = śmierć; `truncated` = limit czasu (domyślnie 300 s) |
| Powtarzalność | ten sam seed i ciąg akcji ⇒ identyczny epizod |

Inne opcje `AsteroidsEnv`: `raw_state=True` (pełny stan świata w `info["state"]`),
`autopilot="Heuristic"` (steruje heurystyka z gry), `obs_config={...}` (liczba slotów, zasięg),
`executable=...` (uruchomienie zbudowanej gry z `-rlPort`, `-batchmode -nographics`),
`render_mode="human"` (spowolnienie do czasu rzeczywistego).

## Replaye (zapis przebiegu gry)

Gra jest w pełni deterministyczna (ziarno + ciąg akcji ⇒ ten sam epizod co do bitu, niezależnie od
tego, co działo się wcześniej w sesji), więc epizod zapisuje się jak partię szachów: pozycja startowa
(ziarno, konfiguracja) + lista ruchów. Opcjonalnie w każdym kroku zapisywany jest też pełny stan
świata – wtedy partię można obejrzeć bez Unity.

Format: JSON Lines (`*.replay.jsonl.gz`) – nagłówek, po jednym rekordzie na krok, stopka:

```
{"type":"header","format":"asteroids-replay","version":1,"seed":123,"env":{"dt":0.02,"frame_skip":4,...},
 "reward_weights":{...},"metadata":{"epoch":200},"has_states":true, ...}
{"type":"step","t":0,"frame":0,"time":0.0,"a":null,"r":0.0,"h":"9c1e...","i":{...},"s":{...}}
{"type":"step","t":1,"frame":4,"time":0.08,"a":[1,1,1],"agent_action":[2,2,1],"r":0.0008,"h":"...","s":{...}}
...
{"type":"footer","steps":812,"terminated":true,"truncated":false,"episode_return":12.3,"stats":{...}}
```

`t` – krok, `frame` – klatka gry (`t·frame_skip`), `a` – komenda [obrót, ciąg, strzał] wysłana w kroku `t`,
`r` – nagroda za krok, `h` – suma kontrolna obserwacji (wykrywa rozjazd przy odtwarzaniu),
`s` – pełny stan świata po kroku (statek, asteroidy, pociski, łowcy, pickupy; współrzędne świata).

Nagrywanie w pętli treningowej – wrapper `ReplayRecorder`:

```python
from asteroids_rl import AsteroidsEnv, ReplayRecorder

epoch = 0
env = ReplayRecorder(AsteroidsEnv(), "replays",
                     should_record=lambda ep: False,             # domyślnie nic nie nagrywaj
                     save_states=True,                           # False = tylko akcje (~6x mniejsze pliki)
                     metadata=lambda: {"epoch": epoch, "agent": "ppo"})
for epoch in range(1000):
    if epoch % 50 == 0:
        env.record_next()                                        # nagraj najbliższy epizod
    ...                                                          # zwykłe env.reset() / env.step()
# ścieżka zapisanego pliku: env.last_path oraz info["replay_path"] w ostatnim kroku epizodu
```

Oglądanie – program okienkowy: dwuklik w `Replaye.bat` (albo `python\.venv\Scripts\python.exe python\scripts\replay_gui.py [KATALOG]`).

- Domyślnie otwiera katalog `../AsteroidsPPO/wyniki` i przeszukuje go razem z podkatalogami.
- Tabela pokazuje nagrania z numerem aktualizacji uczenia, ziarnem, czasem gry, zwrotem i zestrzeleniami. Kliknięcie nagłówka sortuje.
- „Podgląd” odtwarza nagranie bez Unity (podwójne kliknięcie wiersza robi to samo).
- „Odtwórz w Unity” odtwarza w grze z kontrolą zgodności; gra musi być w Play Mode.
- „Eksport GIF…” zapisuje animację do pliku.
- Pole „Prędkość” ustawia tempo odtwarzania.

Oglądanie i analiza z wiersza poleceń:

```powershell
python python\scripts\replay.py list   replays                       # tabela nagrań
python python\scripts\replay.py view   replays\PLIK.replay.jsonl.gz  # podgląd bez Unity (matplotlib)
python python\scripts\replay.py export replays\PLIK.replay.jsonl.gz film.gif --start 20 --end 40
python python\scripts\replay.py unity  replays\PLIK.replay.jsonl.gz --speed 2   # odtworzenie w grze (Play)
python python\scripts\replay.py verify replays\PLIK.replay.jsonl.gz  # czy gra nadal odtwarza zapis 1:1
python python\scripts\replay.py enrich PLIK_akcje.jsonl.gz PLIK_stany.jsonl.gz # dołóż stany do zapisu akcji
```

Podgląd: spacja – pauza, ←/→ – krok (w pauzie) lub ±2 s, ↑/↓ – tempo, Home/End, q.
W Pythonie: `load_replay(path)` zwraca obiekt z `header`, `steps`, `footer`, `actions`, `rewards`.

Uwaga: zapis „tylko akcje” odtwarza się poprawnie tylko na tej samej wersji gry (zmiana balansu lub
kodu zmienia przebieg – `verify` to wykryje). Zapis ze stanami da się obejrzeć zawsze.
