"""Okienkowa przeglądarka replayów (tkinter).

    python scripts/replay_gui.py [KATALOG]

- wybór katalogu (domyślnie przeszukiwany rekurencyjnie, więc można wskazać np. cały katalog wyników
  uczenia AsteroidsPPO/wyniki),
- tabela nagrań: aktualizacja uczenia, ziarno, czas gry, zwrot, sposób zakończenia, zestrzelenia,
  sortowanie kliknięciem w nagłówek kolumny,
- "Podgląd" - odtworzenie bez Unity (okno matplotlib; spacja pauza, strzałki przewijanie/prędkość, q wyjście),
- "Odtwórz w Unity" - odtworzenie w grze (Unity w Play Mode albo build z -rlPort) z kontrolą zgodności,
- "Eksport GIF" - zapis animacji do pliku.
Podwójne kliknięcie wiersza = podgląd. Odtwarzanie działa w osobnym procesie (przycisk "Zatrzymaj").
"""

from __future__ import annotations

import gzip
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

SCRIPT = Path(__file__).resolve().parent / "replay.py"
SUFFIXES = (".replay.jsonl.gz", ".replay.jsonl")

COLUMNS = [  # (klucz, nagłówek, szerokość, wyrównanie)
    ("name", "Plik", 270, "w"),
    ("update", "Aktualizacja", 100, "e"),
    ("gstep", "Krok uczenia", 90, "e"),
    ("seed", "Ziarno", 95, "e"),
    ("steps", "Kroki", 60, "e"),
    ("time", "Czas gry [s]", 85, "e"),
    ("ret", "Zwrot", 70, "e"),
    ("end", "Koniec", 120, "w"),
    ("ast", "Asteroidy", 80, "e"),
    ("hunt", "Łowcy", 55, "e"),
    ("states", "Stany", 50, "center"),
    ("folder", "Folder", 300, "w"),
]


# ======================================================================= odczyt nagłówka i stopki
def read_summary(path: Path) -> dict:
    """Szybki odczyt: nagłówek (1. linia) i stopka (ostatnia), bez parsowania wszystkich kroków."""
    opener = gzip.open if path.suffix == ".gz" else open
    first = last = None
    n_steps = 0                      # rekordy kroków (z rekordem startowym t=0)
    states = True
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if first is None:
                first = line
                continue
            if line.startswith('{"type":"step"'):
                n_steps += 1
                if states and '"s":' not in line:
                    states = False
            last = line
    header = json.loads(first)
    if header.get("format") != "asteroids-replay":
        raise ValueError("to nie jest plik replayu")
    footer = json.loads(last) if last and last.startswith('{"type":"footer"') else {"incomplete": True}
    meta = header.get("metadata", {}) or {}
    stats = footer.get("stats", {}) or {}
    end = ("śmierć" if footer.get("terminated") else "limit czasu" if footer.get("truncated") else "przerwany")
    # ewaluacja w AsteroidsPPO zawsze startuje od ziarna run.eval_seed (domyślnie 1000)
    if meta.get("evaluation") or (str(header.get("seed")) == "1000" and "update" in meta):
        end += " (ewal.)"
    return dict(
        name=path.name, path=str(path), header=header, footer=footer, meta=meta,
        update=meta.get("update", meta.get("epoch", "")), gstep=meta.get("global_step", ""),
        seed=header.get("seed", ""), steps=max(0, n_steps - 1),
        time=round(float(footer.get("episode_time", 0.0)), 1), ret=round(float(footer.get("episode_return", 0.0)), 2),
        end=end, ast=stats.get("kills_asteroids", ""), hunt=stats.get("kills_hunters", ""),
        states="tak" if (states and n_steps) else "nie",
    )


def find_replays(directory: Path, recursive: bool) -> list[Path]:
    it = directory.rglob("*") if recursive else directory.glob("*")
    return sorted(p for p in it if p.is_file() and p.name.endswith(SUFFIXES))


# ======================================================================= okno
class ReplayBrowser(tk.Tk):
    def __init__(self, directory: Path):
        super().__init__()
        self.title("Asteroids RL – przeglądarka replayów")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(1400, int(sw * 0.9))}x{min(760, int(sh * 0.85))}+{int(sw * 0.04)}+{int(sh * 0.04)}")
        self.minsize(900, 500)
        self.rows: dict[str, dict] = {}
        self.proc: subprocess.Popen | None = None
        self.log_q: queue.Queue[str] = queue.Queue()
        self.sort_state: dict[str, bool] = {}

        self.dir_var = tk.StringVar(value=str(directory))
        self.recursive = tk.BooleanVar(value=True)
        self.speed = tk.DoubleVar(value=1.0)
        self.port = tk.IntVar(value=5005)
        self.verify = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="")
        self._build()
        self.after(100, self._pump_log)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.refresh()

    # ------------------------------------------------------------------ układ
    def _build(self):
        top = ttk.Frame(self, padding=(8, 8, 8, 4))
        top.pack(fill="x")
        ttk.Label(top, text="Katalog:").pack(side="left")
        ttk.Entry(top, textvariable=self.dir_var).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(top, text="Wybierz…", command=self.choose_dir).pack(side="left")
        ttk.Checkbutton(top, text="z podkatalogami", variable=self.recursive,
                        command=self.refresh).pack(side="left", padx=8)
        ttk.Button(top, text="Odśwież", command=self.refresh).pack(side="left")

        mid = ttk.PanedWindow(self, orient="vertical")
        mid.pack(fill="both", expand=True, padx=8)

        tbl = ttk.Frame(mid)
        self.tree = ttk.Treeview(tbl, columns=[c[0] for c in COLUMNS], show="headings", selectmode="browse")
        for key, head, width, anchor in COLUMNS:
            self.tree.heading(key, text=head, command=lambda k=key: self.sort_by(k))
            self.tree.column(key, width=width, anchor=anchor, stretch=key in ("name", "folder"))
        ys = ttk.Scrollbar(tbl, orient="vertical", command=self.tree.yview)
        xs = ttk.Scrollbar(tbl, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        tbl.rowconfigure(0, weight=1)
        tbl.columnconfigure(0, weight=1)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.show_details())
        self.tree.bind("<Double-1>", lambda e: self.preview())
        mid.add(tbl, weight=3)

        bottom = ttk.Frame(mid)
        self.details = tk.Text(bottom, height=9, width=60, wrap="word", font=("Consolas", 9))
        self.log = tk.Text(bottom, height=9, width=60, wrap="word", font=("Consolas", 9), background="#f4f4f4")
        self.details.pack(side="left", fill="both", expand=True)
        self.log.pack(side="left", fill="both", expand=True, padx=(6, 0))
        self.details.insert("end", "Wybierz nagranie z listy.")
        self.details.configure(state="disabled")
        mid.add(bottom, weight=1)

        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="Prędkość:").pack(side="left")
        ttk.Spinbox(bar, from_=0.25, to=16, increment=0.25, textvariable=self.speed, width=6).pack(side="left", padx=4)
        ttk.Button(bar, text="▶ Podgląd (bez Unity)", command=self.preview).pack(side="left", padx=(12, 4))
        ttk.Button(bar, text="▶ Odtwórz w Unity", command=self.play_unity).pack(side="left", padx=4)
        ttk.Label(bar, text="port").pack(side="left", padx=(8, 2))
        ttk.Spinbox(bar, from_=1024, to=65535, textvariable=self.port, width=7).pack(side="left")
        ttk.Checkbutton(bar, text="sprawdzaj zgodność", variable=self.verify).pack(side="left", padx=8)
        ttk.Button(bar, text="■ Zatrzymaj", command=self.stop).pack(side="left", padx=4)
        ttk.Button(bar, text="Eksport GIF…", command=self.export_gif).pack(side="left", padx=(12, 4))
        ttk.Label(bar, textvariable=self.status, foreground="#555").pack(side="right")

    # ------------------------------------------------------------------ lista
    def choose_dir(self):
        d = filedialog.askdirectory(initialdir=self.dir_var.get() or ".", title="Katalog z replayami")
        if d:
            self.dir_var.set(d)
            self.refresh()

    def refresh(self):
        d = Path(self.dir_var.get()).expanduser()
        self.tree.delete(*self.tree.get_children())
        self.rows.clear()
        if not d.is_dir():
            self.status.set("katalog nie istnieje")
            return
        self.status.set("wczytywanie…")
        files = find_replays(d, self.recursive.get())

        def work():
            out = []
            for p in files:
                try:
                    row = read_summary(p)
                except Exception as e:  # noqa: BLE001
                    row = dict(name=p.name, path=str(p), end=f"BŁĄD: {e}", header={}, footer={}, meta={})
                try:
                    row["folder"] = str(p.parent.relative_to(d)) if p.parent != d else "."
                except ValueError:
                    row["folder"] = str(p.parent)
                out.append(row)
            self.after(0, lambda: self._fill(out))

        threading.Thread(target=work, daemon=True).start()

    def _fill(self, rows):
        for row in rows:
            iid = self.tree.insert("", "end", values=[row.get(c[0], "") for c in COLUMNS])
            self.rows[iid] = row
        self.status.set(f"{len(rows)} nagrań")
        if rows:
            first = self.tree.get_children()[0]
            self.tree.selection_set(first)
            self.tree.focus(first)

    def sort_by(self, key):
        desc = self.sort_state.get(key, False)
        self.sort_state = {key: not desc}

        def k(iid):
            v = self.rows[iid].get(key, "")
            try:
                return (0, float(v))
            except (TypeError, ValueError):
                return (1, str(v))

        for i, iid in enumerate(sorted(self.tree.get_children(), key=k, reverse=desc)):
            self.tree.move(iid, "", i)

    def selected(self) -> dict | None:
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Replay", "Najpierw wybierz nagranie z listy.")
            return None
        return self.rows[sel[0]]

    def show_details(self):
        sel = self.tree.selection()
        if not sel:
            return
        r = self.rows[sel[0]]
        h, f = r.get("header", {}), r.get("footer", {})
        lines = [r["path"], ""]
        if h:
            env = h.get("env", {})
            lines.append(f"ziarno {h.get('seed')} | krok {env.get('step_seconds')} s "
                         f"(frame_skip {env.get('frame_skip')}) | limit {env.get('max_episode_seconds')} s"
                         + (f" | autopilot {h['autopilot']}" if h.get("autopilot") else ""))
            if r.get("meta"):
                lines.append("metadane: " + ", ".join(f"{k}={v}" for k, v in r["meta"].items()))
            if h.get("created"):
                lines.append(f"utworzono: {h['created']}")
        stats = f.get("stats", {}) or {}
        if stats:
            lines.append("")
            lines += [f"  {k:26s} {v}" for k, v in stats.items() if not isinstance(v, dict)]
            comps = stats.get("episode_reward_components")
            if isinstance(comps, dict):
                lines.append("  składniki nagrody: " + ", ".join(f"{k} {v:.2f}" for k, v in comps.items()
                                                                if isinstance(v, (int, float))))
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("end", "\n".join(lines))
        self.details.configure(state="disabled")

    # ------------------------------------------------------------------ akcje
    def _speed(self) -> float:
        try:
            return max(0.05, float(self.speed.get()))
        except (tk.TclError, ValueError):
            return 1.0

    def preview(self):
        r = self.selected()
        if not r:
            return
        if r.get("states") == "nie":
            messagebox.showwarning("Podgląd", "To nagranie nie zawiera stanów świata - odtwórz je w Unity.")
            return
        self._run(["view", r["path"], "--speed", str(self._speed())], f"podgląd: {r['name']}", exclusive=False)

    def play_unity(self):
        r = self.selected()
        if not r:
            return
        args = ["unity", r["path"], "--speed", str(self._speed()), "--port", str(self.port.get())]
        if not self.verify.get():
            args.append("--no-verify")
        self._run(args, f"Unity: {r['name']} (gra musi być w Play Mode / build z -rlPort {self.port.get()})")

    def export_gif(self):
        r = self.selected()
        if not r:
            return
        if r.get("states") == "nie":
            messagebox.showwarning("Eksport", "To nagranie nie zawiera stanów świata.")
            return
        out = filedialog.asksaveasfilename(defaultextension=".gif", filetypes=[("GIF", "*.gif"), ("MP4", "*.mp4")],
                                           initialfile=r["name"].split(".replay")[0] + ".gif")
        if out:
            self._run(["export", r["path"], out, "--speed", str(self._speed())], f"eksport: {out}")

    def _run(self, args, title, exclusive=True):
        if exclusive and self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno("Replay", "Trwa inne odtwarzanie. Zatrzymać je i uruchomić nowe?"):
                return
            self.stop()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen([sys.executable, str(SCRIPT), *args], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                env=env, creationflags=flags)
        if exclusive:
            self.proc = proc
        self._log(f"▶ {title}\n")

        def reader():
            for line in proc.stdout:
                self.log_q.put(line)
            code = proc.wait()
            self.log_q.put(f"■ zakończono (kod {code})\n\n" if code else "■ zakończono\n\n")

        threading.Thread(target=reader, daemon=True).start()

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            self._log("■ zatrzymano\n")
        self.proc = None

    def _log(self, text):
        self.log.insert("end", text)
        self.log.see("end")

    def _pump_log(self):
        try:
            while True:
                self._log(self.log_q.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self._pump_log)

    def _on_close(self):
        self.stop()
        self.destroy()


def main():
    if os.name == "nt":                       # ostry tekst na ekranach ze skalowaniem (125%, 150%...)
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass
    if len(sys.argv) > 1:
        start = Path(sys.argv[1])
    else:
        here = Path(__file__).resolve().parents[2]
        wyniki = here.parent / "AsteroidsPPO" / "wyniki"
        start = wyniki if wyniki.is_dir() else here / "replays"
    ReplayBrowser(start).mainloop()


if __name__ == "__main__":
    main()
