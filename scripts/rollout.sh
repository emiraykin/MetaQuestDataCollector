#!/usr/bin/env bash

set -e

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <policy name> <checkpoint name> <executed steps per inference>"
  exit 1
fi

POL="$1"
CHECKPOINT="$2"
EXEC="$3"

CMD=(uv run xrc rollout xrcollect.policies.lerobot:LeRobotRunner \
  --policy-arg checkpoint=outputs/train/${POL}/checkpoints/${CHECKPOINT} \
  --policy-arg n_action_steps=${EXEC} \
  --out outputs/eval/${POL}/${CHECKPOINT}.json \
  --save outputs/eval/${POL}/episodes/${CHECKPOINT} \
  --video outputs/eval/${POL}/videos/${CHECKPOINT}
  --seconds 20
  --n 50
)

printf ' %q' "${CMD[@]}"
echo

"${CMD[@]}"
