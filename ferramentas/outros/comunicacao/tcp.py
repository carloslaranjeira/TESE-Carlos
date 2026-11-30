"""Cliente TCP/IP para comunicar com um equipamento (PLC, robô, PC...).

As funções do programa (open_socket_connect / send_data / receive_data /
close_socket) usam um TcpSocketHandle: guarda o endereço, a porta e a ligação.
"""

from __future__ import annotations

import socket
import time

CONNECT_TIMEOUT_S = 4.0
RECEIVE_TIMEOUT_S = 2.0
# Depois de chegar o primeiro bloco, espera este tempo por mais dados da
# mesma mensagem (as mensagens podem chegar partidas em vários pacotes).
_GAP_S = 0.05


def _to_bytes(data) -> bytes:
    """Converte o que o programa quer enviar em bytes."""
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, bool):
        return b"1" if data else b"0"
    if isinstance(data, (int, float)):
        return str(data).encode("ascii")
    if isinstance(data, (list, tuple)):
        if all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255 for v in data):
            return bytes(data)
        raise ValueError(
            "send_data: uma lista só pode ter bytes (inteiros de 0 a 255), "
            "ex.: [2, 48, 49, 3]."
        )
    raise ValueError(
        "send_data: os dados têm de ser texto, um número ou uma lista de bytes."
    )


def _from_bytes(data: bytes):
    """Texto quando a resposta é texto; senão, a lista de bytes."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return list(data)
    body = text.rstrip("\r\n")
    if any(ord(c) < 32 and c not in "\t\r\n" for c in body):
        return list(data)  # tramas binárias (ex.: STX/ETX)
    return body


class TcpSocketHandle:
    """Ligação TCP a um equipamento (como o handle de socket do HALCON)."""

    def __init__(self, host: str, port: int):
        host = str(host).strip()
        if not host:
            raise ValueError("open_socket_connect: o endereço está vazio.")
        if isinstance(port, bool) or not isinstance(port, (int, float)) or int(port) != port:
            raise ValueError(f"open_socket_connect: a porta tem de ser um número inteiro (recebido {port!r}).")
        port = int(port)
        if not 1 <= port <= 65535:
            raise ValueError(f"open_socket_connect: a porta {port} não é válida (1 a 65535).")
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self.closed = False

    # ---------- estado ----------
    @property
    def connected(self) -> bool:
        """True se o socket está ligado."""
        return self._sock is not None

    def __str__(self) -> str:
        """Texto do handle (endereço:porta) para a janela de variáveis."""
        state = "fechado" if self.closed else ("ligado" if self.connected else "desligado")
        return f"TCP {self.host}:{self.port} ({state})"

    __repr__ = __str__

    def _check_open(self, name: str):
        """Erro se o handle já foi fechado."""
        if self.closed or self._sock is None:
            raise ValueError(
                f"{name}: este Socket já foi fechado (close_socket); "
                "abre-o outra vez com open_socket_connect."
            )

    # ---------- ligação ----------
    def connect(self):
        """Abre a ligação TCP (com timeout)."""
        try:
            sock = socket.create_connection((self.host, self.port), timeout=CONNECT_TIMEOUT_S)
        except socket.gaierror:
            raise ValueError(f"open_socket_connect: o endereço '{self.host}' não existe.") from None
        except ConnectionRefusedError:
            raise ValueError(
                f"open_socket_connect: ninguém está à escuta em {self.host}:{self.port} "
                "(verifica se o equipamento/servidor está ligado e a porta)."
            ) from None
        except (TimeoutError, socket.timeout):
            raise ValueError(
                f"open_socket_connect: {self.host}:{self.port} não respondeu em "
                f"{CONNECT_TIMEOUT_S:.0f} s (verifica o IP, a rede e a porta)."
            ) from None
        except OSError as exc:
            raise ValueError(f"open_socket_connect: não foi possível ligar a {self.host}:{self.port} ({exc}).") from None
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock

    def close(self):
        """Fecha o socket e marca o handle como fechado."""
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._sock = None
        self.closed = True

    def _lost(self, name: str, reason: str):
        """Fecha a ligação perdida e lança o erro."""
        self.close()
        return ValueError(f"{name}: {reason} ({self.host}:{self.port}).")

    # ---------- dados ----------
    def send(self, data):
        """Envia dados pela ligação TCP."""
        self._check_open("send_data")
        payload = _to_bytes(data)
        if not payload:
            raise ValueError("send_data: não há dados para enviar.")
        try:
            self._sock.settimeout(CONNECT_TIMEOUT_S)
            self._sock.sendall(payload)
        except (ConnectionError, OSError):
            raise self._lost("send_data", "a ligação foi fechada pelo equipamento") from None

    def receive(self):
        """Recebe uma mensagem (junta as partes que chegam logo a seguir)."""
        self._check_open("receive_data")
        sock = self._sock
        try:
            sock.settimeout(RECEIVE_TIMEOUT_S)
            first = sock.recv(65536)
        except (TimeoutError, socket.timeout):
            raise ValueError(
                f"receive_data: o equipamento não respondeu em {RECEIVE_TIMEOUT_S:.0f} s "
                f"({self.host}:{self.port})."
            ) from None
        except (ConnectionError, OSError):
            raise self._lost("receive_data", "a ligação foi fechada pelo equipamento") from None
        if not first:
            raise self._lost("receive_data", "a ligação foi fechada pelo equipamento")
        data = bytearray(first)
        # Junta o resto da mesma mensagem, se vier partida.
        deadline = time.monotonic() + RECEIVE_TIMEOUT_S
        sock.settimeout(_GAP_S)
        while time.monotonic() < deadline:
            try:
                more = sock.recv(65536)
            except (TimeoutError, socket.timeout):
                break
            except (ConnectionError, OSError):
                break
            if not more:
                break
            data += more
        return _from_bytes(bytes(data))
