"""Zapis przebiegu uczenia do plików CSV (jeden wiersz = jedna aktualizacja / epizod / ewaluacja)."""

from __future__ import annotations

import csv
from pathlib import Path


class CsvLog:
    """Dopisuje słowniki do CSV; nagłówek z kluczy pierwszego wiersza (nowe klucze -> przepisanie pliku)."""

    def __init__(self, path: str | Path | None, keep_existing: bool = False):
        self.path = Path(path) if path else None
        self.rows: list[dict] = []
        self.fields: list[str] = []
        if keep_existing and self.path is not None and self.path.exists():   # wznowienie uczenia
            with open(self.path, newline="", encoding="utf-8") as f:
                rd = csv.DictReader(f)
                self.fields = list(rd.fieldnames or [])
                self.rows = list(rd)
        elif self.path is not None and self.path.exists():
            self.path.unlink()                                                # nowy przebieg - nowy plik

    def write(self, row: dict):
        self.rows.append(dict(row))
        if self.path is None:
            return
        new_keys = [k for k in row if k not in self.fields]
        if new_keys or not self.path.exists():
            self.fields += new_keys
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(self.rows)
        else:
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore").writerow(row)


def read_csv(path: str | Path) -> list[dict]:
    """Wczytuje CSV jako listę słowników z liczbami zamienionymi na float."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            conv = {}
            for k, v in row.items():
                try:
                    conv[k] = float(v)
                except (TypeError, ValueError):
                    conv[k] = v
            out.append(conv)
    return out
