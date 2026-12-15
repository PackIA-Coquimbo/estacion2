#!/usr/bin/env bash
# ==============================================================================
# Prueba de la Estación 2 con las fotos de la carpeta simulacion/:
# califica cada naranja con el promedio de sus 2 fotos y acciona el servo MG996R
# si sale en mal estado.
#
# Uso:  bash scripts/probar_simulacion.sh                  # servo real
#       bash scripts/probar_simulacion.sh --servo-dry-run  # servo simulado
#       FOTOS_DIR=otra_carpeta bash scripts/probar_simulacion.sh
# Los argumentos extra se pasan tal cual a src/inference.py.
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

FOTOS_DIR="${FOTOS_DIR:-simulacion}"
MODELO="weights/orange_model.onnx"

if [ ! -d "$FOTOS_DIR" ]; then
    echo "[ERROR] No existe la carpeta de fotos: $FOTOS_DIR" >&2
    exit 1
fi
if [ ! -f "$MODELO" ]; then
    echo "[ERROR] Falta el modelo: $MODELO" >&2
    exit 1
fi

echo "== Prueba con fotos de $FOTOS_DIR =="
exec python3 src/inference.py --dir "$FOTOS_DIR" --onnx "$MODELO" --servo "$@"
