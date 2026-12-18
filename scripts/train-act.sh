#!/usr/bin/env bash

set -e

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <dataset name> <training iterations> <chunk size>"
  exit 1
fi

DATA="$1"
ITERATIONS="$2"
CHUNK="$3"

CMD=(uv run lerobot-train \
  --dataset.repo_id=xrcollect/${DATA} \
  --dataset.root=data/exports/${DATA} \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=${ITERATIONS} \
  --save_freq=20000 \
  --output_dir=outputs/train/act_${DATA}_n${CHUNK} \
  --job_name=act_${DATA}_n${CHUNK} \
  --policy.type=act \
  --batch_size=8 \
  --policy.chunk_size=${CHUNK} \
  --policy.n_action_steps=${CHUNK} \
  # --policy.temporal_ensemble_coeff=0.01
)

printf ' %q' "${CMD[@]}"
echo

"${CMD[@]}"
