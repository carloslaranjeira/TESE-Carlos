"""Caminhos do projeto usados pelas interfaces (pasta inicial dos diálogos)."""
from pathlib import Path

# Pasta raiz do projeto (a que tem o main.py): comum -> outros ->
# interface_usuario -> raiz.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
