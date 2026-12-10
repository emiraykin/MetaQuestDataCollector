#!/usr/bin/env bash

set -e

if [ "$#" -ne 4 ]; then
  echo "Usage: $0 <policy name> <dataset name> <training iterations> <chunk size>"
  exit 1
fi

POL="$1"
DATA="$2"
ITERATIONS="$3"
CHUNK="$4"

CMD=(uv run lerobot-train \
  --dataset.repo_id=xrcollect/${DATA} \
  --dataset.root=data/exports/${DATA} \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=${ITERATIONS} \
  --save_freq=20000 \
  --output_dir=outputs/train/${POL} \
  --job_name=${POL} \
  --policy.type=act \
  --batch_size=8 \
  --policy.chunk_size=${CHUNK} \
  --policy.n_action_steps=${CHUNK} \
  # --policy.temporal_ensemble_coeff=0.01
)

printf ' %q' "${CMD[@]}"
echo

"${CMD[@]}"
