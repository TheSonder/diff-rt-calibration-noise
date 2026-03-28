#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${SCRIPT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-/home/sonder/miniconda3/envs/sionna0192/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/sonder/Project/rt_diffusion_cir/outputs/hybrid_v3_debug_s1_sionna0192_eval}"
TRAINING_TAG="${TRAINING_TAG:-v3sigma}"
BASE_ITERATIONS="${BASE_ITERATIONS:-10000}"
FORCE_FLAG="${FORCE_FLAG:-}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "missing python: ${PYTHON_BIN}" >&2
  exit 1
fi

cd "${REPO_DIR}/code"

exec "${PYTHON_BIN}" run_iid_ood_retrain.py \
  --repo "${REPO_DIR}" \
  --seeds 1 \
  --include-hybrid \
  --models hybrid \
  --base-iterations "${BASE_ITERATIONS}" \
  --training-tag "${TRAINING_TAG}" \
  --output-dir "${OUTPUT_DIR}" \
  --hybrid-residual-scale-sigma 0.08 \
  --hybrid-lambda-residual-reg 1e-3 \
  --hybrid-freeze-base-steps 2000 \
  --hybrid-finetune-base-lr-scale 0.2 \
  ${FORCE_FLAG}
