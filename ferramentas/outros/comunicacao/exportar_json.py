"""Exportar variáveis do programa para um ficheiro JSON (ex.: coordenadas dos
centroides para uma CNC).

Duas funções do programa (Run):

    select_variables (CentroidRow, CentroidColumn, Dados)
        Dados = {'CentroidRow': ..., 'CentroidColumn': ...} — o último
        argumento é a variável de saída; os outros são as variáveis a enviar.

    write_json (Dados, 'C:/cnc', 'centroides')
        Grava Dados no ficheiro centroides.json dentro da pasta C:/cnc (cria a
        pasta se não existir; substitui o ficheiro anterior).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

SELECT_USAGE = "select_variables (Variavel1, Variavel2, ..., Dados)"
WRITE_USAGE = "write_json (Dados, Pasta, Nome)"


def json_value(value, name: str = "valor"):
    """O valor do programa em tipos que o JSON aceita (números, texto, listas,
    dicionários). ValueError se não houver forma de o escrever."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name}: o valor {value} não se pode escrever em JSON.")
        return float(value)
    if isinstance(value, dict):
        return {str(k): json_value(v, f"{name}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v, f"{name}[{i}]") for i, v in enumerate(value)]
    # numpy (escalares e arrays) sem importar o numpy aqui.
    if hasattr(value, "tolist") and hasattr(value, "dtype"):
        return json_value(value.tolist(), name)
    raise ValueError(
        f"{name}: {type(value).__name__} não se pode escrever em JSON "
        "(só números, texto e listas)."
    )


def select_variables(names: list[str], values: list) -> dict:
    """Dicionário nome -> valor das variáveis escolhidas, pela ordem escrita."""
    if not names:
        raise ValueError(f"Uso: {SELECT_USAGE}.")
    data = {}
    for name, value in zip(names, values):
        if name in data:
            raise ValueError(f"select_variables: {name} está repetida.")
        data[name] = json_value(value, name)
    return data


def write_json(data, folder, name) -> Path:
    """Grava os dados no ficheiro <Pasta>/<Nome>.json (UTF-8, indentado). O
    nome sem extensão leva .json. A escrita é atómica: quem lê (a CNC) nunca
    vê um ficheiro a meio."""
    if not isinstance(folder, str) or not folder.strip():
        raise ValueError("write_json: a pasta é um texto (ex.: 'C:/cnc').")
    if not isinstance(name, (str, int, float)) or isinstance(name, bool) or not str(name).strip():
        raise ValueError("write_json: o nome do ficheiro é um texto (ex.: 'centroides').")
    name = str(name).strip()
    if any(c in name for c in '\\/:*?"<>|'):
        raise ValueError(
            f"write_json: o nome '{name}' não pode ter \\ / : * ? \" < > | "
            "(a pasta vai no argumento Pasta)."
        )
    target = Path(folder.strip()) / name
    if target.suffix.lower() != ".json":
        target = target.with_name(target.name + ".json")
    text = json.dumps(json_value(data, "Dados"), ensure_ascii=False, indent=2)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(
            prefix=f".{target.name}.", dir=target.parent
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                file.write(text + "\n")
            os.replace(temporary, target)
        except OSError:
            Path(temporary).unlink(missing_ok=True)
            raise
    except OSError as exc:
        raise ValueError(f"write_json: não foi possível gravar {target}: {exc}") from None
    return target
