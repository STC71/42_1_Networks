#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
RUN_FLAKE8=1

for argument in "$@"; do
    case "$argument" in
        --no-flake8)
            RUN_FLAKE8=0
            ;;
        -h|--help)
            printf 'Uso: ./run_test.sh [--no-flake8]\n'
            exit 0
            ;;
        *)
            printf 'Argumento desconocido: %s\n' "$argument" >&2
            exit 2
            ;;
    esac
done

cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1

"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))'
"$PYTHON" -c 'import torch; print(f"PyTorch {torch.__version__}")'
"$PYTHON" - <<'PY'
import pathlib

for source in pathlib.Path(".").glob("ex*/*.py"):
    compile(source.read_text(), str(source), "exec")
PY
printf '[OK] Python, PyTorch y sintaxis\n'

if [[ "$RUN_FLAKE8" -eq 1 ]]; then
    if "$PYTHON" -m flake8 --version >/dev/null 2>&1; then
        "$PYTHON" -m flake8 ex00 ex01 ex02 ex03 ex04
        printf '[OK] flake8\n'
    else
        printf '[AVISO] flake8 no está instalado; se omite el estilo.\n'
    fi
fi

mlp_output="$("$PYTHON" ex00/mlp.py)"
grep -Fq 'Output shape: torch.Size([5, 3])' <<<"$mlp_output"
printf '%s\n' "$mlp_output"
printf '[OK] Exercise 00 · forma de salida\n'

activation_output="$("$PYTHON" ex01/activations.py)"
grep -Fq 'Sigmoid:' <<<"$activation_output"
grep -Fq 'Tanh  :' <<<"$activation_output"
printf '%s\n' "$activation_output"
printf '[OK] Exercise 01 · tres activaciones\n'

step_output="$("$PYTHON" ex02/train_step.py)"
grep -Fq 'Loss decreased: True' <<<"$step_output"
printf '%s\n' "$step_output"
printf '[OK] Exercise 02 · la loss disminuye en el ejemplo\n'

training_output="$("$PYTHON" ex03/train.py)"
validation_accuracy="$(
    awk -F': ' '/Validation accuracy:/ {print $2}' <<<"$training_output"
)"
"$PYTHON" -c \
    'import sys; sys.exit(float(sys.argv[1]) <= 0.90)' \
    "$validation_accuracy"
printf '%s\n' "$training_output"
printf '[OK] Exercise 03 · validation accuracy > 0.90\n'

dataloader_output="$("$PYTHON" ex04/dataloader.py)"
grep -Fq 'Batches per epoch: 8' <<<"$dataloader_output"
"$PYTHON" - "$dataloader_output" <<'PY'
import sys

lines = sys.argv[1].splitlines()
accuracies = [
    float(line.split(": ", 1)[1])
    for line in lines
    if "accuracy:" in line
]
if len(accuracies) != 2 or min(accuracies) <= 0.90:
    raise SystemExit("Expected train and validation accuracy above 0.90")
PY
printf '%s\n' "$dataloader_output"
printf '[OK] Exercise 04 · mini-batches y accuracies > 0.90\n'

printf '\nTodas las comprobaciones han terminado correctamente.\n'
