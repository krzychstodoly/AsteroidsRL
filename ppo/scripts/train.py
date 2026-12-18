"""Pojedyncze uczenie PPO z wiersza poleceń.

Przykłady (z katalogu projektu):
    python -m scripts.train --config configs/asteroids_base.json --steps 300000 --seed 0
    python -m scripts.train --config configs/asteroids_base.json --set cfg.lr=1e-4 --set cfg.ent_coef=0.02
    python -m scripts.train --env cartpole --env-kw max_steps=200 --steps 40000      # test poprawności
    python -m scripts.train --resume wyniki/cli/run/checkpoints/last.npz --steps 600000
Wartości --set / --env-kw są parsowane jako JSON (1e-4, [128,128], null, true), w razie błędu jako tekst.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppo.config import merge_spec, resolve, set_path, to_json  # noqa: E402
from ppo.trainer import load_checkpoint, train  # noqa: E402


def parse_value(s: str):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="plik JSON ze specyfikacją (algo/env/env_kw/cfg/run)")
    ap.add_argument("--env", help="nadpisuje spec['env']: asteroids | cartpole | ballbeam | mountaincar")
    ap.add_argument("--env-kw", action="append", default=[], metavar="KLUCZ=WARTOŚĆ")
    ap.add_argument("--set", action="append", default=[], metavar="ŚCIEŻKA=WARTOŚĆ",
                    help="np. cfg.lr=1e-4, run.eval_every=5")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="katalog przebiegu (domyślnie wyniki/cli/<data>_<env>_s<seed>)")
    ap.add_argument("--resume", help="checkpoint .npz do kontynuacji (specyfikacja z checkpointu)")
    ap.add_argument("--init", help="checkpoint .npz z wagami startowymi (douczanie z nową specyfikacją; "
                                   "kroki, harmonogramy i skala nagrody od zera)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.resume:
        _, meta, _ = load_checkpoint(args.resume)
        spec = meta["spec"]
        args.seed = meta["seed"]
    elif args.config:
        spec = json.loads(Path(args.config).read_text(encoding="utf-8"))
    else:
        spec = dict(algo="ppo", env="asteroids")
    if args.env:
        spec["env"] = args.env
    for kv in args.env_kw:
        k, v = kv.split("=", 1)
        spec = merge_spec(spec, {"env_kw": {k: parse_value(v)}})
    for kv in args.set:
        k, v = kv.split("=", 1)
        spec = set_path(spec, k, parse_value(v))
    full = resolve(spec)

    if args.out:
        out = Path(args.out)
    elif args.resume:
        out = Path(args.resume).resolve().parents[1]
    else:
        out = Path("wyniki") / "cli" / f"{time.strftime('%Y%m%d_%H%M%S')}_{full['env']}_s{args.seed}"
    print("specyfikacja:\n" + to_json(full))
    print("katalog przebiegu:", out)
    r = train(spec, args.seed, args.steps, run_dir=out, verbose=not args.quiet, resume=args.resume,
              init=args.init)
    print(f"\nkoniec: {r['steps']} kroków, {r['updates']} aktualizacji, {r['wall_time'] / 60:.1f} min | "
          f"zwrot końcowy (20 ost.) {r['final']:.2f} | ewaluacja {r['eval']:.2f} ± {r['eval_std']:.2f}")
    print("checkpointy:", out / "checkpoints")


if __name__ == "__main__":
    main()
