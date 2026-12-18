"""Eksperymenty: powtórzenia dla wielu ziaren, porównanie wariantów, przegląd parametru (sweep), siatka (grid).

Konwencja jak w lab_ppo.py / rl_deep.py, z dodatkami potrzebnymi przy długim uczeniu na grze:
  - każdy przebieg ma katalog  <out>/<eksperyment>/<wariant>/seed<k>/  (CSV, checkpointy, replaye),
  - przebiegi zakończone (jest summary.json) są wczytywane z dysku zamiast liczone ponownie,
    więc przerwany eksperyment można po prostu uruchomić jeszcze raz (skip_done=True),
  - zbiorcze wyniki: <out>/<eksperyment>/summary.csv i summary.json, wykresy *.png.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .config import merge_spec, resolve, set_path, to_json
from .logger import CsvLog, read_csv
from .trainer import steps_to_threshold, train


def slug(name: str) -> str:
    s = re.sub(r"[^\w.=+-]+", "_", str(name), flags=re.UNICODE).strip("_")
    return s or "wariant"


# ======================================================================= pojedyncze przebiegi
def load_run(run_dir: str | Path) -> dict:
    """Wczytuje zakończony przebieg z katalogu (bez sieci - do podsumowań i wykresów)."""
    run_dir = Path(run_dir)
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    eps = read_csv(run_dir / "episodes.csv") if (run_dir / "episodes.csv").exists() else []
    logs = read_csv(run_dir / "progress.csv") if (run_dir / "progress.csv").exists() else []
    evals = read_csv(run_dir / "eval.csv") if (run_dir / "eval.csv").exists() else []
    out = dict(summ)
    out["returns"] = np.array([e["ret"] for e in eps], float)
    out["ends"] = np.array([e["step"] for e in eps], float)
    out["episodes"] = eps
    out["logs"] = logs
    out["evals"] = evals
    return out


def run_spec(spec: dict, seeds: list[int], steps: int, out_dir: str | Path | None = None,
             skip_done: bool = True, verbose: bool = True) -> list[dict]:
    """Uczy specyfikację dla każdego ziarna. out_dir = katalog wariantu (podkatalogi seed<k>)."""
    runs = []
    for sd in seeds:
        rd = Path(out_dir) / f"seed{sd}" if out_dir else None
        if rd is not None and skip_done and (rd / "summary.json").exists():
            r = load_run(rd)
            if verbose:
                print(f"    ziarno {sd}: wczytano z {rd}")
        else:
            if verbose:
                print(f"    ziarno {sd}: uczenie ({steps} kroków)" + (f" -> {rd}" if rd else ""))
            r = train(spec, sd, steps, run_dir=rd, verbose=verbose)
            r.pop("agent", None)
        runs.append(r)
        if verbose:
            thr = resolve(spec)["run"]["thr"]
            print(f"    ziarno {sd}: zwrot końcowy {r['final']:.2f}, ewaluacja {r['eval']:.2f}, "
                  f"kroki do progu: {r['solved_step'] if thr is not None else '-'}")
    return runs


# ======================================================================= podsumowania
def summarize(runs: list[dict], thr=None, window: int = 20) -> dict:
    """Jak rl_deep.summarize: odsetek udanych powtórzeń, kroki do progu, zwrot końcowy, ewaluacja."""
    st = [steps_to_threshold(r["returns"], r["ends"], thr, window) for r in runs]
    ok = [s for s in st if s is not None]
    final = [float(np.mean(r["returns"][-window:])) if len(r["returns"]) else np.nan for r in runs]
    ev = [r.get("eval", np.nan) for r in runs]
    best = [r.get("best_eval") if r.get("best_eval") is not None else np.nan for r in runs]
    out = dict(n_runs=len(runs),
               solved_frac=(len(ok) / len(runs)) if thr is not None else float("nan"),
               steps_mean=float(np.mean(ok)) if ok else float("nan"),
               steps_std=float(np.std(ok)) if len(ok) > 1 else 0.0,
               final_mean=float(np.nanmean(final)), final_std=float(np.nanstd(final)),
               eval_mean=float(np.nanmean(ev)), eval_std=float(np.nanstd(ev)),
               best_eval_mean=float(np.nanmean(best)) if not np.all(np.isnan(best)) else float("nan"),
               n_params=runs[0].get("n_params"),
               wall_time_mean=float(np.mean([r.get("wall_time", np.nan) for r in runs])))
    # statystyki gry z końcowej ewaluacji (np. czas przeżycia, zestrzelenia) - średnia po ziarnach
    keys = set()
    for r in runs:
        fe = r.get("final_eval") or (r["evals"][-1] if r.get("evals") else {})
        keys |= {k for k in fe if k.startswith("eval_") and k not in ("eval_mean", "eval_std", "eval_returns",
                                                                       "eval_replay")}
    for k in sorted(keys):
        vals = []
        for r in runs:
            fe = r.get("final_eval") or (r["evals"][-1] if r.get("evals") else {})
            if isinstance(fe.get(k), (int, float)):
                vals.append(fe[k])
        if vals:
            out[k] = float(np.mean(vals))
    return out


def print_summary(name: str, s: dict, thr=None):
    st = f"{s['steps_mean']:.0f} ± {s['steps_std']:.0f}" if s.get("solved_frac", 0) > 0 else "brak"
    succ = f"sukces {100 * s['solved_frac']:3.0f}% | kroki do progu: {st:>14s} | " if thr is not None else ""
    extra = f" | czas gry {s['eval_episode_time']:.1f} s" if "eval_episode_time" in s else ""
    print(f"  {name:32s} {succ}zwrot końcowy {s['final_mean']:8.2f} ± {s['final_std']:6.2f} | "
          f"ewaluacja {s['eval_mean']:8.2f} ± {s['eval_std']:6.2f}{extra} | parametrów: {s['n_params']}")


def _save_table(exp_dir: Path, rows: list[dict], name: str = "summary"):
    exp_dir.mkdir(parents=True, exist_ok=True)
    log = CsvLog(exp_dir / f"{name}.csv")
    for r in rows:
        log.write(r)
    (exp_dir / f"{name}.json").write_text(to_json(rows), encoding="utf-8")


# ======================================================================= tryby
def compare_specs(base: dict, variants: dict[str, dict], seeds, steps, out_dir=None, skip_done=True):
    """variants: {nazwa: nadpisania specyfikacji}. Zwraca ({nazwa: runs}, {nazwa: podsumowanie})."""
    thr = resolve(base)["run"]["thr"]
    window = resolve(base)["run"]["window"]
    results, summ, rows = {}, {}, []
    for name, over in variants.items():
        print(f"[{name}]")
        spec = merge_spec(base, over)
        vd = Path(out_dir) / slug(name) if out_dir else None
        if vd:
            vd.mkdir(parents=True, exist_ok=True)
            (vd / "variant.json").write_text(to_json(dict(name=name, override=over, spec=resolve(spec))),
                                             encoding="utf-8")
        results[name] = run_spec(spec, seeds, steps, vd, skip_done)
        summ[name] = summarize(results[name], thr, window)
        rows.append(dict(variant=name, **summ[name]))
        if out_dir:
            _save_table(Path(out_dir), rows)
    print(f"\nPodsumowanie (próg = {thr}, {len(seeds)} powtórzeń):")
    for n, s in summ.items():
        print_summary(n, s, thr)
    return results, summ


def sweep_variants(param: str, values: list) -> dict[str, dict]:
    """Warianty przeglądu jednego parametru: {"cfg.lr=0.001": {...}, ...}."""
    return {f"{param}={v}": set_path({}, param, v) for v in values}


def grid_specs(base: dict, variants: dict[str, dict], param: str, values: list, seeds, steps,
               out_dir=None, skip_done=True):
    """Każdy wariant x każda wartość parametru. Zwraca {wariant: {str(wartość): podsumowanie}}."""
    thr = resolve(base)["run"]["thr"]
    window = resolve(base)["run"]["window"]
    table, rows, all_runs = {}, [], {}
    for name, over in variants.items():
        table[name] = {}
        for v in values:
            label = f"{name}, {param}={v}"
            print(f"[{label}]")
            spec = set_path(merge_spec(base, over), param, v)
            vd = Path(out_dir) / slug(name) / slug(f"{param}={v}") if out_dir else None
            runs = run_spec(spec, seeds, steps, vd, skip_done)
            all_runs[label] = runs
            s = summarize(runs, thr, window)
            table[name][str(v)] = s
            rows.append(dict(variant=name, param=param, value=str(v), **s))
            if out_dir:
                _save_table(Path(out_dir), rows)
            print_summary(label, s, thr)
    return table, all_runs
