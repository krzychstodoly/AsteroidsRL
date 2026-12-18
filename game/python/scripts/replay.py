"""Narzędzia do replayów (zapisów przebiegu gry).

    python scripts/replay.py list   replays/                 # tabela nagrań w katalogu
    python scripts/replay.py info   PLIK                     # szczegóły jednego nagrania
    python scripts/replay.py view   PLIK [--speed 2] [--start 30]      # podgląd bez Unity (matplotlib)
    python scripts/replay.py export PLIK out.gif [--start 0 --end 20 --stride 2]
    python scripts/replay.py unity  PLIK [--speed 1]         # odtworzenie w grze (Unity w Play Mode)
    python scripts/replay.py verify PLIK                     # szybka symulacja w Unity + kontrola zgodności
    python scripts/replay.py enrich PLIK WYJŚCIE             # replay 'tylko akcje' -> replay ze stanami
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asteroids_rl.replay import list_replays, load_replay, play_in_unity  # noqa: E402


def cmd_list(args):
    files = list_replays(args.directory)
    if not files:
        print("Brak plików replayu w", args.directory)
        return
    for f in files:
        try:
            r = load_replay(f)
            print(f"{f.name:48s} {r.summary()}")
        except Exception as e:  # noqa: BLE001
            print(f"{f.name:48s} BŁĄD: {e}")


def cmd_info(args):
    r = load_replay(args.file)
    h = r.header
    print(r.summary())
    print(f"  utworzono:     {h.get('created')}")
    print(f"  środowisko:    {h['env']}")
    print(f"  autopilot:     {h.get('autopilot')}")
    print(f"  wagi nagrody:  {h.get('reward_weights')}")
    print(f"  gra:           {h.get('game')}")
    print(f"  metadane:      {r.metadata}")
    print(f"  kompletny:     {r.complete}")
    stats = r.footer.get("stats", {})
    for k, v in stats.items():
        print(f"    {k:28s} {v}")


def cmd_view(args):
    from asteroids_rl.viewer import ReplayViewer
    ReplayViewer(load_replay(args.file), view_height=args.height, speed=args.speed,
                 start_time=args.start).show()


def cmd_export(args):
    from asteroids_rl.viewer import ReplayViewer, use_headless_backend
    use_headless_backend()
    v = ReplayViewer(load_replay(args.file), view_height=args.height, speed=args.speed)
    out = v.save(args.out, start=args.start, end=args.end, stride=args.stride)
    print("Zapisano", out)


def cmd_unity(args):
    r = load_replay(args.file)
    print("Odtwarzanie w Unity:", r.summary())
    res = play_in_unity(r, port=args.port, speed=None if args.fast else args.speed, verify=not args.no_verify)
    print(res)


def cmd_verify(args):
    r = load_replay(args.file)
    res = play_in_unity(r, port=args.port, speed=None, verify=True, announce=False)
    print(res)
    sys.exit(0 if res.ok else 1)


def cmd_enrich(args):
    r = load_replay(args.file)
    res = play_in_unity(r, port=args.port, speed=None, verify=True, announce=False, record_states_to=args.out)
    print(res)
    print("Zapisano replay ze stanami:", args.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list"); p.add_argument("directory", nargs="?", default="replays"); p.set_defaults(fn=cmd_list)
    p = sub.add_parser("info"); p.add_argument("file"); p.set_defaults(fn=cmd_info)

    p = sub.add_parser("view"); p.add_argument("file")
    p.add_argument("--speed", type=float, default=1.0); p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--height", type=float, default=5.0, help="wysokość widoku w jednostkach świata")
    p.set_defaults(fn=cmd_view)

    p = sub.add_parser("export"); p.add_argument("file"); p.add_argument("out")
    p.add_argument("--start", type=float, default=0.0); p.add_argument("--end", type=float, default=None)
    p.add_argument("--stride", type=int, default=1, help="co który krok (zmniejsza plik)")
    p.add_argument("--speed", type=float, default=1.0); p.add_argument("--height", type=float, default=5.0)
    p.set_defaults(fn=cmd_export)

    for name, fn in (("unity", cmd_unity), ("verify", cmd_verify)):
        p = sub.add_parser(name); p.add_argument("file"); p.add_argument("--port", type=int, default=5005)
        if name == "unity":
            p.add_argument("--speed", type=float, default=1.0)
            p.add_argument("--fast", action="store_true", help="bez czekania (najszybciej)")
            p.add_argument("--no-verify", action="store_true")
        p.set_defaults(fn=fn)

    p = sub.add_parser("enrich"); p.add_argument("file"); p.add_argument("out")
    p.add_argument("--port", type=int, default=5005); p.set_defaults(fn=cmd_enrich)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
