"""Wykresy wyników (matplotlib): krzywe uczenia, diagnostyka PPO, słupki, siatka, ewaluacje.

Funkcje przyjmują listy przebiegów (słowniki z train() lub experiments.load_run()), jak w rl_deep.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _plt():
    import matplotlib
    if matplotlib.get_backend().lower() not in ("agg",) and not _has_display():
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _has_display() -> bool:
    import os
    return os.name == "nt" or bool(os.environ.get("DISPLAY"))


def moving_avg(x, w=20):
    x = np.asarray(x, float)
    if len(x) == 0:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        a = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[a]) / (i + 1 - a)
    return out


def curve_on_grid(run, grid, window=20):
    m = moving_avg(run["returns"], window)
    ends = np.asarray(run["ends"])
    out = np.full(len(grid), np.nan)
    for k, g in enumerate(grid):
        j = np.searchsorted(ends, g, side="right") - 1
        if j >= 0:
            out[k] = m[j]
    return out


def plot_curves(results: dict, total_steps: int, thr=None, title="", window=20,
                ylabel="zwrot z epizodu (średnia ruchoma)"):
    """results: {nazwa: lista przebiegów}. Średnia ± odchylenie standardowe po ziarnach."""
    plt = _plt()
    grid = np.linspace(0, total_steps, 101)[1:]
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, runs in results.items():
        C = np.array([curve_on_grid(r, grid, window) for r in runs])
        with np.errstate(all="ignore"):
            mu, sd = np.nanmean(C, 0), np.nanstd(C, 0)
        ax.plot(grid, mu, label=name, lw=2)
        ax.fill_between(grid, mu - sd, mu + sd, alpha=0.2)
    if thr is not None:
        ax.axhline(thr, color="gray", ls="--", lw=1, label="próg")
    ax.set_xlabel("kroki środowiska")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, ls="--", alpha=0.6)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


PPO_DIAG_KEYS = [("ret", "zwrot (10 ost. epizodów)"), ("kl", "przybliżone KL (stara–nowa polityka)"),
                 ("clipfrac", "odsetek obciętych próbek"), ("entropy", "entropia polityki"),
                 ("ev", "wyjaśniona wariancja V"), ("vloss", "strata krytyka"),
                 ("epochs", "wykonane epoki (target_kl)"), ("lr", "współczynnik uczenia"),
                 ("std", "sigma (akcje ciągłe)")]


def plot_ppo_diag(results: dict | list, title="", keys=PPO_DIAG_KEYS):
    """Diagnostyka PPO po aktualizacjach. results: lista przebiegów albo {nazwa: lista przebiegów}."""
    plt = _plt()
    if isinstance(results, list):
        results = {"": results}
    keys = [(k, lab) for k, lab in keys
            if any(not np.all(np.isnan([float(l.get(k, np.nan)) for l in r["logs"]]))
                   for runs in results.values() for r in runs if r["logs"])]
    ncol = 3
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(13, 3.2 * nrow), squeeze=False)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, (k, lab) in zip(axs.ravel(), keys):
        for ci, (name, runs) in enumerate(results.items()):
            for j, r in enumerate(runs):
                x = [float(l["step"]) for l in r["logs"]]
                y = [float(l.get(k, np.nan)) for l in r["logs"]]
                ax.plot(x, y, alpha=0.7, color=colors[ci % len(colors)],
                        label=name if (j == 0 and name) else None)
        if k == "kl":
            ax.set_yscale("log")
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("kroki środowiska")
        ax.grid(True, ls="--", alpha=0.6)
    for ax in axs.ravel()[len(keys):]:
        ax.axis("off")
    if len(results) > 1:
        axs.ravel()[0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_eval(results: dict, key="eval_mean", ylabel="zwrot ewaluacji", title=""):
    """Wyniki ewaluacji okresowej (run.eval_every) w funkcji kroków; średnia ± odchylenie po ziarnach."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, runs in results.items():
        series = [([float(e["step"]) for e in r["evals"]], [float(e.get(key, np.nan)) for e in r["evals"]])
                  for r in runs if r.get("evals")]
        if not series:
            continue
        n = min(len(s[0]) for s in series)
        x = np.array(series[0][0][:n])
        Y = np.array([s[1][:n] for s in series])
        mu, sd = np.nanmean(Y, 0), np.nanstd(Y, 0)
        ax.plot(x, mu, marker="o", label=name)
        ax.fill_between(x, mu - sd, mu + sd, alpha=0.2)
    ax.set_xlabel("kroki środowiska")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, ls="--", alpha=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_bars(summaries: dict, key="eval_mean", errkey="eval_std", ylabel="zwrot ewaluacji", title=""):
    plt = _plt()
    names = list(summaries)
    vals = [summaries[n].get(key, np.nan) for n in names]
    errs = [summaries[n].get(errkey, 0.0) for n in names]
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(names)), 4.5))
    ax.bar(range(len(names)), np.nan_to_num(vals), yerr=errs, capsize=4, color="tab:blue", alpha=0.85)
    for i, n in enumerate(names):
        sf = summaries[n].get("solved_frac", float("nan"))
        if not np.isnan(sf):
            ax.text(i, np.nan_to_num(vals[i]), f"{100 * sf:.0f}% udanych", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", ls="--", alpha=0.6)
    fig.tight_layout()
    return fig


def plot_grid(table: dict, values, param, key="final_mean", errkey="final_std", ylabel="zwrot końcowy", title=""):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(values))
    for name, row in table.items():
        y = np.array([row[str(v)].get(key, np.nan) for v in values], float)
        e = np.array([row[str(v)].get(errkey, 0.0) for v in values], float)
        ax.errorbar(x, y, yerr=None if errkey == key else e, marker="o", capsize=3, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in values])
    ax.set_xlabel(param)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, ls="--", alpha=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def save(fig, path: str | Path, show: bool = False):
    plt = _plt()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print("zapisano:", path)
    if show:
        plt.show()
    else:
        plt.close(fig)
