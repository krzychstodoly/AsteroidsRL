"""Niskopoziomowe połączenie TCP z mostem w Unity (PythonBridge.cs).

Ramka wiadomości: 4 bajty długości (uint32 little-endian) + JSON w UTF-8.
Na każdą komendę Unity odpowiada dokładnie jedną wiadomością.
"""

from __future__ import annotations

import json
import socket
import struct
import time
from typing import Any


class BridgeError(RuntimeError):
    """Unity odrzuciło komendę (odpowiedź typu "error") albo zerwało połączenie."""


class UnityConnection:
    def __init__(self, host: str = "127.0.0.1", port: int = 5005,
                 connect_timeout: float = 60.0, io_timeout: float = 120.0):
        self.host = host
        self.port = port
        self.connect_timeout = connect_timeout
        self.io_timeout = io_timeout
        self._sock: socket.socket | None = None

    # ------------------------------------------------------------------ connect
    def connect(self) -> None:
        """Łączy się z Unity, ponawiając próby do `connect_timeout` sekund
        (Unity musi być w Play Mode albo uruchomiony jako build)."""
        deadline = time.monotonic() + self.connect_timeout
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                s = socket.create_connection((self.host, self.port), timeout=2.0)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.settimeout(self.io_timeout)
                self._sock = s
                return
            except OSError as e:  # odmowa połączenia - Unity jeszcze nie słucha
                last_err = e
                time.sleep(0.5)
        raise ConnectionError(
            f"Nie udało się połączyć z Unity na {self.host}:{self.port} w {self.connect_timeout:.0f} s. "
            f"Czy gra jest uruchomiona (Play Mode w edytorze albo build z -rlPort {self.port})? "
            f"Ostatni błąd: {last_err}")

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    # ------------------------------------------------------------------ I/O
    def request(self, message: dict[str, Any]) -> dict[str, Any]:
        """Wysyła komendę i zwraca odpowiedź. Odpowiedź typu "error" -> BridgeError."""
        self._send(message)
        reply = self._recv()
        if reply.get("type") == "error":
            raise BridgeError(reply.get("message", "unknown error"))
        return reply

    def _send(self, message: dict[str, Any]) -> None:
        if self._sock is None:
            raise BridgeError("Brak połączenia z Unity.")
        body = json.dumps(message, separators=(",", ":")).encode("utf-8")
        self._sock.sendall(struct.pack("<I", len(body)) + body)

    def _recv(self) -> dict[str, Any]:
        header = self._recv_exact(4)
        (length,) = struct.unpack("<I", header)
        return json.loads(self._recv_exact(length).decode("utf-8"))

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        chunks = []
        remaining = n
        while remaining > 0:
            chunk = self._sock.recv(min(remaining, 1 << 20))
            if not chunk:
                self.close()
                raise BridgeError("Unity zamknęło połączenie.")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)
