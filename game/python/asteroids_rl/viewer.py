"""Podgląd replayu bez Unity (matplotlib). Wymaga replayu z zapisanymi stanami (has_states).

Sterowanie w oknie:
    spacja        pauza / wznowienie
    → / ←         krok do przodu / do tyłu (w pauzie), poza pauzą przewija o 2 s
    ↑ / ↓         szybciej / wolniej (x2 / x0.5)
    Home / End    początek / koniec
    q             zamknij
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Polygon, Rectangle

from .replay import Replay

BG = "#0b0f1a"
COLORS = {
    "player": "#4fc3f7",
    "player_invuln": "#b3e5fc",
    "player_bullet": "#80deea",
    "asteroid": "#8d8d8d",
    "asteroid_shooter": "#ff9800",
    "asteroid_charging": "#ff5252",
    "enemy_bullet": "#ff1744",
    "hunter": "#e040fb",
    "hunter_charging": "#ff4081",
    "health": "#69f0ae",
    "weapon": "#ffd740",
    "text": "#e0e0e0",
}
TURN_LABEL = {-1: "◄", 0: "·", 1: "►"}
THRUST_LABEL = {-1: "hamuj", 0: "dryf", 1: "ciąg"}


def _sign(x: float) -> int:
    return 0 if abs(x) < 0.33 else (1 if x > 0 else -1)


class ReplayViewer:
    def __init__(self, replay: Replay, view_height: float = 5.0, aspect: float = 16 / 9,
                 speed: float = 1.0, start_time: float = 0.0):
        if not replay.has_states:
            raise ValueError("Ten replay nie zawiera stanów świata. Odtwórz go w Unity "
                             "albo uzupełnij stany: python scripts/replay.py enrich PLIK WYJŚCIE")
        self.r = replay
        self.half_h = view_height / 2
        self.half_w = self.half_h * aspect
        self.speed = speed
        self.paused = False
        self.idx = min(len(replay.steps) - 1, max(0, int(round(start_time / replay.step_seconds))))
        self.cum_return = [0.0]
        for rec in replay.steps[1:]:
            self.cum_return.append(self.cum_return[-1] + rec.get("r", 0.0))

        self.fig, self.ax = plt.subplots(figsize=(11, 6.6))
        self.fig.patch.set_facecolor(BG)
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.11)
        self.timer = None

    # ------------------------------------------------------------------ rysowanie
    def draw(self, idx: int):
        ax = self.ax
        ax.cla()
        ax.set_facecolor(BG)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#263238")

        rec = self.r.steps[idx]
        s = rec["s"]
        p = s["player"]
        cx, cy = p["pos"]
        ax.set_xlim(cx - self.half_w, cx + self.half_w)
        ax.set_ylim(cy - self.half_h, cy + self.half_h)
        ax.set_aspect("equal")

        # siatka tła (pokazuje ruch statku w nieskończonym świecie)
        g = 1.0
        x0 = math.floor((cx - self.half_w) / g) * g
        y0 = math.floor((cy - self.half_h) / g) * g
        for k in range(int(2 * self.half_w / g) + 2):
            ax.axvline(x0 + k * g, color="#16202e", lw=0.6, zorder=0)
        for k in range(int(2 * self.half_h / g) + 2):
            ax.axhline(y0 + k * g, color="#16202e", lw=0.6, zorder=0)

        patches, faces, edges = [], [], []

        def add(patch, face, edge="none"):
            patches.append(patch)
            faces.append(face)
            edges.append(edge)

        for a in s.get("asteroids", []):
            face = COLORS["asteroid_charging"] if a.get("charging") else COLORS["asteroid"]
            edge = COLORS["asteroid_shooter"] if a.get("shooter") else "#bdbdbd"
            add(Circle(a["pos"], a.get("radius", 0.1)), face, edge)

        for h in s.get("hunters", []):
            face = COLORS["hunter_charging"] if h.get("charging") else COLORS["hunter"]
            rad = h.get("radius", 0.12)
            add(Circle(h["pos"], rad), face, "white")
            frac = max(0.0, min(1.0, h["hp"] / max(1e-6, h.get("hp_max", h["hp"]))))
            bx, by = h["pos"][0] - rad, h["pos"][1] + rad + 0.05
            add(Rectangle((bx, by), 2 * rad, 0.03), "#424242")
            add(Rectangle((bx, by), 2 * rad * frac, 0.03), "#ff5252")

        for pk in s.get("pickups", []):
            color = COLORS["health"] if pk["kind"] == "Health" else COLORS["weapon"]
            add(Circle(pk["pos"], max(0.05, pk.get("radius", 0.05))), color, "white")
            if pk["kind"] == "Weapon":
                ax.text(pk["pos"][0], pk["pos"][1], str(pk["tier"]), color="black", fontsize=7,
                        ha="center", va="center", zorder=6, weight="bold")

        for b in s.get("enemy_projectiles", []):
            add(Circle(b["pos"], max(0.025, b.get("radius", 0.035))), COLORS["enemy_bullet"])
        for b in s.get("player_projectiles", []):
            add(Circle(b["pos"], 0.02), COLORS["player_bullet"])

        if patches:
            ax.add_collection(PatchCollection(patches, facecolors=faces, edgecolors=edges,
                                              linewidths=1.0, zorder=3, match_original=False))

        # statek: trójkąt w kierunku dziobu (transform.up = obrót osi Y o heading)
        th = math.radians(p.get("heading_deg", 0.0))
        fwd = (-math.sin(th), math.cos(th))
        right = (fwd[1], -fwd[0])
        size = max(0.08, p.get("radius", 0.05) * 1.8)
        tip = (cx + fwd[0] * size * 1.3, cy + fwd[1] * size * 1.3)
        left_pt = (cx - fwd[0] * size - right[0] * size * 0.8, cy - fwd[1] * size - right[1] * size * 0.8)
        right_pt = (cx - fwd[0] * size + right[0] * size * 0.8, cy - fwd[1] * size + right[1] * size * 0.8)
        color = COLORS["player_invuln"] if p.get("invulnerable") else COLORS["player"]
        ax.add_patch(Polygon([tip, left_pt, right_pt], closed=True, facecolor=color, edgecolor="white",
                             lw=1.0, zorder=5))
        a = rec.get("a")
        if a and a[1] > 0.5:  # płomień przy ciągu
            flame = (cx - fwd[0] * size * 1.8, cy - fwd[1] * size * 1.8)
            ax.add_patch(Polygon([left_pt, right_pt, flame], closed=True, facecolor="#ff9100",
                                 edgecolor="none", zorder=4, alpha=0.8))

        self._hud(idx, rec, p)

    def _hud(self, idx: int, rec, p):
        n = len(self.r.steps) - 1
        meta = "  ".join(f"{k}: {v}" for k, v in self.r.metadata.items())
        self.fig.suptitle(f"REPLAY  seed {self.r.seed}   {meta}", color=COLORS["text"], fontsize=11,
                          x=0.01, ha="left")
        a = rec.get("a")
        act = "start" if a is None else f"{TURN_LABEL[_sign(a[0])]} {THRUST_LABEL[_sign(a[1])]}{'  STRZAŁ' if a[2] > 0.5 else ''}"
        info = rec.get("i", {})
        hp = p.get("hp", 0)
        lines = (f"t = {rec.get('time', 0):6.2f} s   krok {idx}/{n}   klatka {rec.get('frame', 0)}   "
                 f"tempo x{self.speed:g}{'   [PAUZA]' if self.paused else ''}\n"
                 f"HP {hp:5.1f}   broń: {p.get('weapon', '?')} (tier {p.get('weapon_tier', '?')})   "
                 f"zestrzelone: asteroidy {info.get('kills_asteroids', 0)}, łowcy {info.get('kills_hunters', 0)}   "
                 f"zwrot {self.cum_return[idx]:7.2f}   akcja: {act}")
        self.ax.text(0.0, -0.02, lines, transform=self.ax.transAxes, color=COLORS["text"],
                     fontsize=9, family="monospace", va="top", linespacing=1.5)
        if idx == n and self.r.footer:
            end = "ZNISZCZONY" if self.r.footer.get("terminated") else "KONIEC CZASU"
            self.ax.text(0.5, 0.5, end, transform=self.ax.transAxes, color="#ff5252", fontsize=28,
                         ha="center", va="center", weight="bold", zorder=10)

    # ------------------------------------------------------------------ interakcja
    def _tick(self):
        if not self.paused:
            if self.idx < len(self.r.steps) - 1:
                self.idx += 1
            else:
                self.paused = True
        self.draw(self.idx)
        self.fig.canvas.draw_idle()

    def _restart_timer(self):
        if self.timer is not None:
            self.timer.stop()
        self.timer = self.fig.canvas.new_timer(interval=max(1, int(1000 * self.r.step_seconds / self.speed)))
        self.timer.add_callback(self._tick)
        self.timer.start()

    def _on_key(self, event):
        last = len(self.r.steps) - 1
        jump = int(round(2.0 / self.r.step_seconds))
        if event.key == " ":
            self.paused = not self.paused
        elif event.key == "right":
            self.idx = min(last, self.idx + (1 if self.paused else jump))
        elif event.key == "left":
            self.idx = max(0, self.idx - (1 if self.paused else jump))
        elif event.key == "up":
            self.speed = min(32.0, self.speed * 2)
            self._restart_timer()
        elif event.key == "down":
            self.speed = max(0.125, self.speed / 2)
            self._restart_timer()
        elif event.key == "home":
            self.idx = 0
        elif event.key == "end":
            self.idx = last
        elif event.key == "q":
            plt.close(self.fig)
            return
        self.draw(self.idx)
        self.fig.canvas.draw_idle()

    def show(self):
        for k in ("keymap.back", "keymap.forward", "keymap.home", "keymap.quit"):
            plt.rcParams[k] = []
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.draw(self.idx)
        self._restart_timer()
        plt.show()

    # ------------------------------------------------------------------ eksport
    def save(self, path: str | Path, fps: float | None = None, start: float = 0.0, end: float | None = None,
             stride: int = 1, progress: bool = True):
        """Zapisuje animację do .gif (Pillow) albo .mp4 (wymaga ffmpeg)."""
        from matplotlib.animation import FFMpegWriter, PillowWriter

        path = Path(path)
        step_s = self.r.step_seconds
        i0 = max(0, int(round(start / step_s)))
        i1 = len(self.r.steps) - 1 if end is None else min(len(self.r.steps) - 1, int(round(end / step_s)))
        frames = list(range(i0, i1 + 1, max(1, stride)))
        fps = fps or (1.0 / (step_s * max(1, stride))) * self.speed
        if path.suffix.lower() == ".gif":
            writer = PillowWriter(fps=fps)
        else:
            if not FFMpegWriter.isAvailable():
                raise RuntimeError("Zapis .mp4 wymaga ffmpeg w PATH - użyj rozszerzenia .gif.")
            writer = FFMpegWriter(fps=fps)
        with writer.saving(self.fig, str(path), dpi=90):
            for n, i in enumerate(frames):
                self.draw(i)
                writer.grab_frame()
                if progress and n % 50 == 0:
                    print(f"  klatka {n}/{len(frames)}", flush=True)
        plt.close(self.fig)
        return path


def use_headless_backend():
    """Backend bez okna (do zapisu plików na serwerze/CI)."""
    matplotlib.use("Agg")
