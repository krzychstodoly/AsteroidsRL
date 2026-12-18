# AsteroidsRL — PPO od zera w grze Asteroids (Unity)

Projekt z przedmiotu „Uczenie się ze wzmocnieniem” (WEiI PRz, 2026/2027).

| Katalog | Zawartość |
|---|---|
| [`game/`](game/) | gra 2D w Unity 6 jako środowisko RL: most TCP Unity↔Python, pakiet `asteroids_rl` (Gymnasium), agenci bazowi, zapis i odtwarzanie replayów, przeglądarka replayów (`game/Replaye.bat`) |
| [`ppo/`](ppo/) | implementacja PPO od zera (NumPy): aktor-krytyk, GAE, wiele instancji gry, eksperymenty, wykresy, curriculum |
| [`report/`](report/) | raport (LaTeX) z wykresami |

Szczegóły: [`game/README.md`](game/README.md) (środowisko) i [`ppo/README.md`](ppo/README.md) (uczenie).

## Szybki start

1. Unity 6 (6000.5): otwórz `game/`, zbuduj grę skryptem `game/AgentScripts/BuildGame.cs`
   (wynik: `game/Build/Asteroids.exe`) albo uruchom scenę `Level1` w edytorze (Play = nasłuch na porcie 5005).
2. Python ≥ 3.10:
   ```
   cd ppo
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   python -m scripts.train --config configs/asteroids_tylko_przetrwanie.json --steps 35000000 --out wyniki/przetrwanie/seed0
   ```
3. Podgląd nagranych epizodów: `game\Replaye.bat`.

Grafiki „Lunar Lander” są w domenie publicznej (CC0, mattwalkden.itch.io).
