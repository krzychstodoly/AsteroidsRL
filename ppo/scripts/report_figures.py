"""Wykresy do raportu: porównanie wariantów nagrody, krzywa uczenia, diagnostyka PPO, łowca.

    python -m scripts.report_figures --runs wyniki --out ../report/figures
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = [("ppo_dlugie", "nagroda bazowa (zestrzelenia)", "#1f77b4"),
        ("ppo_przetrwanie", "zestrzelenia + przeżycie 0,5/s", "#ff7f0e"),
        ("ppo_tylko_przetrwanie", "tylko przeżycie 1/s", "#2ca02c")]
BASELINES = [("heurystyka (obserwacja agenta)", 37.5), ("heurystyka gry (pełny stan)", 41.6), ("losowy", 16.1)]


def rd(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def smooth(y, w):
    y = np.asarray(y, float)
    if len(y) < w:
        return y
    return np.convolve(y, np.ones(w) / w, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="wyniki")
    ap.add_argument("--out", default="../report/figures")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. czas przeżycia w ewaluacji - trzy warianty nagrody + agenci bazowi
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for name, label, c in RUNS:
        p = runs / name / "seed0" / "eval.csv"
        if not p.exists():
            continue
        v = rd(p)
        x = np.array([float(r["step"]) for r in v]) / 1e6
        y = np.array([float(r["eval_episode_time"]) for r in v])
        ax.plot(x, y, color=c, alpha=0.25, lw=1)
        ax.plot(x[4:], smooth(y, 5), color=c, lw=2, label=label)
    for (label, val), ls in zip(BASELINES, ["--", "-.", ":"]):
        ax.axhline(val, color="gray", ls=ls, lw=1.2, label=label)
    ax.set_xlabel("kroki środowiska [mln]")
    ax.set_ylabel("czas przeżycia w ewaluacji [s]")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "porownanie_nagrod_czas.pdf")
    fig.savefig(out / "porownanie_nagrod_czas.png", dpi=150)
    plt.close(fig)

    # 2. krzywa uczenia najlepszego wariantu (czas epizodów w trakcie uczenia)
    p = runs / "ppo_tylko_przetrwanie" / "seed0" / "episodes.csv"
    if p.exists():
        e = rd(p)
        x = np.array([float(r["step"]) for r in e]) / 1e6
        y = np.array([float(r["episode_time"]) for r in e])
        w = 500
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        ax.plot(x, y, ".", ms=1, alpha=0.08, color="#2ca02c")
        ax.plot(x[w - 1:], smooth(y, w), color="#145214", lw=2, label=f"średnia z {w} epizodów")
        ax.set_xlabel("kroki środowiska [mln]")
        ax.set_ylabel("czas epizodu [s]")
        ax.set_ylim(0, np.percentile(y, 99.5) * 1.05)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "krzywa_uczenia.pdf")
        fig.savefig(out / "krzywa_uczenia.png", dpi=150)
        plt.close(fig)

    # 3. diagnostyka PPO
    p = runs / "ppo_tylko_przetrwanie" / "seed0" / "progress.csv"
    if p.exists():
        g = rd(p)
        x = np.array([float(r["step"]) for r in g]) / 1e6
        keys = [("kl", "przybliżona KL"), ("clipfrac", "odsetek przyciętych"), ("entropy", "entropia polityki"),
                ("ev", "wariancja wyjaśniona krytyka")]
        fig, axs = plt.subplots(2, 2, figsize=(7.5, 4.6), sharex=True)
        for axx, (k, t) in zip(axs.flat, keys):
            y = np.array([float(r[k]) for r in g])
            axx.plot(x, y, lw=0.6, alpha=0.4, color="#555")
            axx.plot(x[19:], smooth(y, 20), lw=1.6, color="#005664")
            axx.set_title(t, fontsize=9)
        for axx in axs[1]:
            axx.set_xlabel("kroki [mln]")
        fig.tight_layout()
        fig.savefig(out / "ppo_diagnostyka.pdf")
        fig.savefig(out / "ppo_diagnostyka.png", dpi=150)
        plt.close(fig)

    # 4. łowca: zestrzeleni łowcy na epizod w trakcie douczania (z etapami curriculum)
    p = runs / "ppo_lowca" / "seed0" / "episodes.csv"
    if p.exists():
        e = rd(p)
        x = np.array([float(r["step"]) for r in e]) / 1e6
        k = np.array([float(r["kills_hunters"]) for r in e])
        t = np.array([float(r["episode_time"]) for r in e])
        st = np.array([int(r.get("stage") or 0) for r in e])
        w = 200
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        ax.plot(x[w - 1:], smooth(k, w), color="#b85600", lw=2, label="zestrzeleni łowcy / epizod")
        ax.set_xlabel("kroki douczania [mln]")
        ax.set_ylabel("łowcy / epizod", color="#b85600")
        ax2 = ax.twinx()
        ax2.plot(x[w - 1:], smooth(t, w), color="#2ca02c", lw=1.5, label="czas epizodu")
        ax2.set_ylabel("czas epizodu [s]", color="#2ca02c")
        ax2.grid(False)
        for s in np.unique(st)[1:]:
            ax.axvline(x[np.argmax(st == s)], color="gray", ls="--", lw=1)
            ax.text(x[np.argmax(st == s)], ax.get_ylim()[1] * 0.95, f" etap {s}", fontsize=8, va="top")
        fig.tight_layout()
        fig.savefig(out / "lowca_douczanie.pdf")
        fig.savefig(out / "lowca_douczanie.png", dpi=150)
        plt.close(fig)
    print("zapisano wykresy w", out)


if __name__ == "__main__":
    main()
