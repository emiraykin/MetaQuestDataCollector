#!/usr/bin/env bash

set -e

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo "Usage: $0 <policy name> <checkpoint name> <executed steps per\
    inference> [temporal ensemble coeff]"
  echo "  With a coefficient (ACT only, e.g. 0.01) the policy predicts every\
    frame and executed steps must be 1."
  exit 1
fi

POL="$1"
CHECKPOINT="$2"
EXEC="$3"
TE="${4:-}"

RUN="n${EXEC}"
EXTRA=()
if [ -n "$TE" ]; then
  RUN="te${TE}"
  EXTRA=(--policy-arg temporal_ensemble_coeff=${TE})
fi
OUT=outputs/eval/${POL}/${CHECKPOINT}/${RUN}

CMD=(uv run xrc rollout xrcollect.policies.lerobot:LeRobotRunner
  --policy-arg checkpoint=outputs/train/${POL}/checkpoints/${CHECKPOINT}
  --policy-arg n_action_steps=${EXEC}
  "${EXTRA[@]}"
  --out ${OUT}/results.json
  --save ${OUT}/episodes
  --video ${OUT}/videos
  --seconds 20
  --n 50
)

printf ' %q' "${CMD[@]}"
echo

"${CMD[@]}"
