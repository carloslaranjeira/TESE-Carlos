"""Cliente OPC UA para comunicar com um PLC (usado pelo código do programa).

As funções do programa (open/connect/set/get/disconnect/close_opc_ua_server)
usam um OpcUaHandle: guarda o URL e, depois de ligado, a sessão com o servidor.
"""

from __future__ import annotations

import logging
import re

TIMEOUT_S = 4.0
# Os avisos internos da biblioteca (sessão, segurança) não interessam aqui:
# os erros chegam ao programa como mensagens.
logging.getLogger("asyncua").setLevel(logging.ERROR)
_URL = re.compile(r"opc\.tcp://[^\s/:]+(?::\d{1,5})?(?:/.*)?")


def _library():
    """Importa a biblioteca opcua (erro claro se não estiver instalada)."""
    try:
        from asyncua import sync, ua  # noqa: PLC0415
    except ImportError as exc:
        raise ValueError(
            "A biblioteca OPC UA não está instalada. Instala-a com: "
            "pip install asyncua"
        ) from exc
    return sync, ua


class OpcUaHandle:
    """Ligação a um servidor OPC UA (como o handle do HALCON)."""

    def __init__(self, url: str):
        url = str(url).strip()
        if not _URL.fullmatch(url):
            raise ValueError(
                f"URL OPC UA inválido: '{url}' (ex.: 'opc.tcp://192.168.1.10:4840')."
            )
        self.url = url
        self._client = None
        self.closed = False

    # ---------- estado ----------
    @property
    def connected(self) -> bool:
        """True se a ligação ao servidor está aberta."""
        return self._client is not None

    def __str__(self) -> str:
        """Texto do handle (URL) para a janela de variáveis."""
        state = "fechado" if self.closed else ("ligado" if self.connected else "desligado")
        return f"OPC UA {self.url} ({state})"

    __repr__ = __str__

    def _check_open(self):
        """Erro se o handle já foi fechado."""
        if self.closed:
            raise ValueError(
                "Este OpcUaHandle já foi fechado (close_opc_ua_server); "
                "abre-o outra vez com open_opc_ua_server."
            )

    # ---------- ligação ----------
    def connect(self):
        """Liga ao servidor OPC UA (se ainda não estiver ligado)."""
        self._check_open()
        if self.connected:
            return
        sync, _ = _library()
        client = sync.Client(self.url, timeout=TIMEOUT_S)
        try:
            client.connect()
        except Exception as exc:  # noqa: BLE001 - erros de rede variados
            try:
                client.disconnect()
            except Exception:  # noqa: BLE001
                pass
            if isinstance(exc, (TimeoutError, OSError)):
                reason = (
                    f"o servidor não respondeu em {TIMEOUT_S:.0f} s "
                    "(verifica o IP, a porta, a rede e se o servidor OPC UA do "
                    "PLC está ativo)"
                )
            else:
                reason = _reason(exc)
            raise ValueError(
                f"Não foi possível ligar ao servidor OPC UA {self.url}: {reason}."
            ) from None
        self._client = client

    def disconnect(self):
        """Desliga do servidor (ignora erros ao desligar)."""
        client, self._client = self._client, None
        if client is not None:
            try:
                client.disconnect()
            except Exception:  # noqa: BLE001 - a ligação pode já ter caído
                pass

    def close(self):
        """Desliga e marca o handle como fechado."""
        self.disconnect()
        self.closed = True

    # ---------- valores ----------
    def _node(self, node_id: str):
        """Nó OPC UA com esse NodeId (liga primeiro, se preciso)."""
        self._check_open()
        self.connect()          # o set/get ligam sozinhos se for preciso
        node_id = str(node_id).strip()
        try:
            return self._client.get_node(node_id)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"NodeId inválido: '{node_id}' ({_reason(exc)}).") from None

    def write(self, node_id: str, value):
        """Escreve `value` no nó, convertido para o tipo da variável do PLC."""
        _, ua = _library()
        node = self._node(node_id)
        try:
            variant_type = node.read_data_type_as_variant_type()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"O nó '{node_id}' não existe no servidor ou não é uma variável "
                f"({_reason(exc)})."
            ) from None
        converted = _convert(value, variant_type, ua)
        try:
            node.write_value(ua.DataValue(ua.Variant(converted, variant_type)))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"O PLC recusou a escrita em '{node_id}' ({_reason(exc)})."
            ) from None

    def read(self, node_id: str):
        """Lê o valor de um nó OPC UA."""
        node = self._node(node_id)
        try:
            value = node.read_value()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"Não foi possível ler '{node_id}' ({_reason(exc)})."
            ) from None
        if isinstance(value, (list, tuple)):
            return [_plain(item) for item in value]
        return _plain(value)


def _reason(exc: Exception) -> str:
    """Mensagem curta de uma exceção (ou o nome do tipo, se vazia)."""
    text = str(exc).strip()
    return text or type(exc).__name__


_INTEGER_RANGES = {
    "SByte": (-2**7, 2**7 - 1), "Byte": (0, 2**8 - 1),
    "Int16": (-2**15, 2**15 - 1), "UInt16": (0, 2**16 - 1),
    "Int32": (-2**31, 2**31 - 1), "UInt32": (0, 2**32 - 1),
    "Int64": (-2**63, 2**63 - 1), "UInt64": (0, 2**64 - 1),
}


def _convert(value, variant_type, ua):
    """Valor do programa -> valor do tipo da variável do PLC."""
    name = variant_type.name
    if isinstance(value, list):
        return [_convert(item, variant_type, ua) for item in value]
    if name == "Boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise ValueError(
            f"A variável do PLC é Boolean: usa true/false ou 1/0 (recebeu {value!r})."
        )
    if name in _INTEGER_RANGES:
        if isinstance(value, bool):
            value = int(value)
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if not isinstance(value, int):
            raise ValueError(f"A variável do PLC é {name}: precisa de um inteiro (recebeu {value!r}).")
        low, high = _INTEGER_RANGES[name]
        if not low <= value <= high:
            raise ValueError(f"O valor {value} não cabe numa variável {name} ({low} a {high}).")
        return value
    if name in ("Float", "Double"):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        raise ValueError(f"A variável do PLC é {name}: precisa de um número (recebeu {value!r}).")
    if name == "String":
        return value if isinstance(value, str) else str(value)
    return value


def _plain(value):
    """Valor lido -> tipo simples para as variáveis do programa."""
    if isinstance(value, (bool, int, float, str)):
        return value
    return str(value)
