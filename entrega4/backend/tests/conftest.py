"""Configuración de pytest: la raíz del proyecto debe estar en sys.path para importar `backend.app...`."""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
