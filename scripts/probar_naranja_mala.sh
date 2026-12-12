#!/usr/bin/env bash
# ==============================================================================
# Prueba del servo MG996R con una sola foto (por defecto prueba-6.1.jpg).
# La foto se califica con el modelo FP32 y, si sale en mal estado, se acciona
# la barrera deflectora.
#
# Uso:  bash scripts/probar_naranja_mala.sh                    # servo real
#       bash scripts/probar_naranja_mala.sh --servo-dry-run    # servo simulado
#       FOTO=otra.jpg bash scripts/probar_naranja_mala.sh
# Los argumentos extra se pasan tal cual a src/inference.py.
#
# Ojo: detén antes el servicio para que no compita por el GPIO del servo:
#       sudo systemctl stop estacion2.service
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

FOTO="${FOTO:-prueba-6.1.jpg}"
MODELO="weights/orange_model.onnx"
PYTHON="$PROJECT_ROOT/.venv-pi/bin/python"
[ -x "$PYTHON" ] || PYTHON=python3

if [ ! -f "$FOTO" ]; then
    echo "[ERROR] No existe la foto: $FOTO" >&2
    exit 1
fi
if [ ! -f "$MODELO" ]; then
    echo "[ERROR] Falta el modelo: $MODELO" >&2
    exit 1
fi

# El servo solo se acciona con fotos nombradas <uid>-<naranja>.<foto>:
# se crea un enlace temporal con ese formato (naranja 1, foto 1).
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
EXT="${FOTO##*.}"
ln -s "$(realpath "$FOTO")" "$TMP_DIR/prueba-1.1.$EXT"

echo "== Prueba de servo con $FOTO (modelo $MODELO) =="
"$PYTHON" src/inference.py \
    --onnx "$MODELO" \
    --image "$TMP_DIR/prueba-1.1.$EXT" \
    --expected-photos 1 \
    --servo "$@"
