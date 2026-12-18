# Training and evaluating a policy

From recorded takes to a policy that drives the arms: export a LeRobot dataset, train with LeRobot, measure the
success rate in sim, then drive with it in VR. xrcollect does no training itself. It hands LeRobot a dataset and
loads the checkpoint that comes back. The examples use the cup task and ACT; any task works the same way.

```text
data/episodes/*.hdf5 --xrc export--> data/exports/<set> --lerobot-train--> outputs/train/<run>/checkpoints/<step>
                                                                                  |
                                              xrc rollout  <----------------------+---->  xrc serve --policy
                                          (success rate, headless)                       (VR, shared control)
```

## Install

```bash
uv sync --extra lerobot --extra train    # LeRobot + torch; name every extra you want on each uv sync
                                         # + --extra cu126 on older GPUs (GTX 10xx), --extra cpu without one
```

`lerobot` is enough to export and to run a checkpoint (`xrc rollout`, `xrc serve --policy`). `train` adds what
`lerobot-train` needs.

## Export

```bash
uv run xrc export cups_v2_25fps --exporter lerobot --cameras left,right,cam_wrist --fps 25
```

- **Episodes:** only the takes the curate rules keep (successful, not rejected in review), the same selection as
  the Episodes tab.
- **Cameras:** images are rendered now from the recorded states, at 224×224 by default.
- **Frame rate:** `--fps` keeps every n-th step of the 50 Hz recording. It must divide 50: 50, 25, 10, ...
- **Manifest:** `xrcollect_manifest.json` in the export holds the feature layout (state channels, cameras, image
  size, fps). The runner in step 5 reads it back, so the policy sees the same inputs at run time.

## Train

```bash
uv run lerobot-train \
  --dataset.repo_id=xrcollect/cups_v2_25fps --dataset.root=data/exports/cups_v2_25fps \
  --dataset.eval_split=0.1 --eval_steps=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=8 --steps=100000 --save_freq=20000 \
  --output_dir=outputs/train/act_cups_v2_25fps --job_name=act_cups_v2_25fps
```

| Flag | What it does |
| --- | --- |
| `--dataset.eval_split=0.1` | holds out 10% of the episodes for validation: whole episodes, the last ones by index (not random) |
| `--eval_steps=2000` | logs `eval_loss` on the held-out episodes every 2000 steps |
| `--policy.push_to_hub=false` | without it, LeRobot uploads the model to the Hugging Face Hub |
| `--save_freq=20000` | a checkpoint every 20k steps, in `outputs/train/<run>/checkpoints/<step>/` |
| `--output_dir` | must be new for every run (LeRobot refuses an existing one unless resuming) |

- **Tracking:** add `--trackio.enable=true`, then `uv run trackio show --project lerobot`. Runs stay local.
- **Speed:** on an 8 GB laptop RTX 4070, ACT with three 224×224 cameras at batch size 8 runs at about 12 steps/s
  with 1.4 GB of GPU memory, so 100k steps take about 2 h 20 min.
- **Running it in the background:** append `> outputs/logs/<run>.log 2>&1`, then check the loss with
  `grep eval_loss outputs/logs/<run>.log`.
- **Training on, or resuming a stopped run:** start from a checkpoint's saved config; `--steps` is the new total.
  The run continues in the same `--output_dir`, with the optimizer state and step count of that checkpoint:

  ```bash
  uv run lerobot-train --resume=true --steps=200000 \
    --config_path=outputs/train/act_cups_v2_25fps/checkpoints/100000/pretrained_model/train_config.json
  ```

### Reading the losses (ACT)

| Name | Meaning |
| --- | --- |
| `l1_loss` | mean absolute error between the predicted and the recorded actions, over the whole chunk (`chunk_size` = 100 steps, 4 s at 25 fps) and every action dimension, in **normalized** units (each dimension scaled to std 1). 0.1 = off by a tenth of that joint's spread. |
| `kld_loss` | KL term of ACT's VAE: keeps the "style" latent `z` close to a standard normal. Drops to ~0 early. |
| `loss` | what is optimized: `l1_loss + 10 × kld_loss` |
| `eval_loss` | L1 on the held-out episodes with `z = 0`, as at run time (no KL term). **Compare it with `l1_loss`, not with `loss`.** |
| `grdn` | gradient norm before clipping (clipped at 10) |

`eval_loss` is **open-loop**: every frame gets the recorded observation, so it never shows the errors a policy
makes by driving itself into states it hasn't seen. Use it to spot overfitting: training L1 keeps falling while
`eval_loss` stays flat or rises. Don't use it to decide whether a policy works. With ACT on ~100 episodes,
`eval_loss` usually flattens after 10–20k steps while closed-loop success can keep changing, so test each
checkpoint in sim (next step).

## Evaluate in sim: `xrc rollout`

```bash
uv run xrc rollout xrcollect.policies.lerobot:LeRobotRunner \
  --policy-arg checkpoint=outputs/train/act_cups_v2_25fps/checkpoints/100000 \
  --policy-arg n_action_steps=50 \
  --n 50 --out outputs/eval/act_cups_v2_25fps/100000.json
```

It prints one line per episode and the rate at the end:

```text
act_cups_v2_25fps@100000 on stack_cups (version 806152417e3f62d3): 50 episodes, 40 s each
    0  seed  384246851  fail      40.0 s  stages 0/1
    4  seed  602975432  success   14.1 s  stages 1/1
  ...
success 25/50 (50%), mean time 18.9 s
```

`stages` is the furthest stage reached (a fail at 1/1 was stacked but never let go or came to rest); `mean time` is
over the successful episodes. A warning that the policy "was trained on task versions ..." means the task changed
since the export: the rollout still runs, but check that the change doesn't alter what the policy sees.

- **What it does:** runs a policy runner headless, with no server or headset, on `--n` start layouts and prints
  success or failure per episode and the success rate.
- **Start layouts:** they come from the `eval` seed stream, so they never match a recorded take and are the same
  for every checkpoint. That makes runs comparable.
- **Same loop as live:** the policy's targets go through the same safety filter and control step as in
  `xrc serve`.
- **End of an episode:** at the task's success check, or after `--seconds` (default 40).
- **No latency by default:** the sim waits while the policy computes, as in most simulation benchmarks, so inference
  time costs no sim time. `--policy-arg delay=<frames>` simulates a real robot's latency instead: a chunk planned
  from the image at frame t takes over at t + delay, from its entry `delay` (the entries before it are already in
  the past), and the previous chunk keeps playing meanwhile. Re-plans stay every `n_action_steps` frames, and
  `delay + n_action_steps` must fit in the chunk (100 for ACT). At 25 fps one frame is 40 ms. Since the delay is
  a fixed number rather than the GPU's speed, runs stay comparable.

| Option | |
| --- | --- |
| `--policy-arg key=value` | constructor arguments of the runner (repeatable) |
| `--task` | task folder (default: the config's `task`) |
| `--n`, `--seconds` | episodes, time limit per episode |
| `--save <dir>` | save every rollout as an episode file: watch with `xrc replay <file>` or `xrc serve --out <dir>` (Episodes tab) |
| `--video <dir>` | one MP4 per episode, `ep000_success.mp4` / `ep001_fail.mp4`: the scene cameras side by side at 25 fps (needs `ffmpeg`) |
| `--video-cameras a,b` | which cameras go in the videos (default: all of the scene's) |
| `--out <file.json>` | per-episode results (seed, success, time, stages reached) |
| `--viewer` | watch live in MuJoCo's viewer, slowed to real time; closing the window stops the run |
| `--no-safety` | skip the safety filter |

The viewer and the videos also show what the policy is doing: the policy frame, which chunk runs and at which
entry, when the next image is taken, `CALCULATING` (yellow in videos) while a delayed chunk is on its way and
`APPLIED` (green) when a new chunk takes over. Any runner can supply these rows through an optional
`overlay() -> [(label, text, kind)]` method.

The LeRobot runner takes `n_action_steps` (actions executed per prediction) and, for ACT,
`temporal_ensemble_coeff`. With a coefficient (0.01 as in the ACT paper), the policy predicts a chunk every
frame and executes the weighted mean of every chunk that covers that frame; this implies `n_action_steps=1` and
needs no retraining. Use it instead of a small `n_action_steps` when you want the policy to re-plan often:
consecutive chunks tend to disagree where they meet, so re-planning every few frames without averaging makes
the arm dither. On `cups_wide_ee_10hz` at 140k (chunk 20 at 10 fps), going from `n_action_steps=20` to 2 dropped
success from about 50% to 8%, and the commanded motion reversed direction on half of the 10 Hz steps.

`scripts/rollout.sh <run> <checkpoint> <n_action_steps> [coeff]` writes each setting to its own folder,
`outputs/eval/<run>/<checkpoint>/n<steps>/` or `.../te<coeff>/` (`results.json`, `episodes/`, `videos/`).

To compare checkpoints:

```bash
for c in 020000 040000 060000 080000 100000; do
  uv run xrc rollout xrcollect.policies.lerobot:LeRobotRunner \
    --policy-arg checkpoint=outputs/train/act_cups_v2_25fps/checkpoints/$c --policy-arg n_action_steps=50 \
    --n 50 --out outputs/eval/act_cups_v2_25fps/$c.json
done
```

To watch what a policy does, keep the episodes and videos of a run:

```bash
uv run xrc rollout xrcollect.policies.lerobot:LeRobotRunner \
  --policy-arg checkpoint=outputs/train/act_cups_v2_25fps/checkpoints/100000 --policy-arg n_action_steps=50 \
  --n 50 --save outputs/eval/best/episodes --video outputs/eval/best/videos
uv run xrc replay outputs/eval/best/episodes/episode_000003.hdf5    # one rollout in the viewer
uv run xrc serve --out outputs/eval/best/episodes                    # all of them in the Episodes tab
```

The videos are named by result (`ep003_fail.mp4`), so `ls outputs/eval/best/videos/*_fail.mp4` lists the failures.

### Example: `act_cups_v2_25fps` (108 training episodes, ACT)

Success over 50 episodes; "every" is the time between two predictions (`n_action_steps` / fps):

| Policy | every | success |
| --- | --- | --- |
| 25 fps, 100k, `n_action_steps=50` | 2 s | **50%** (47% over 100 episodes) |
| 25 fps, 100k, `n_action_steps=100` | 4 s | 34% |
| 25 fps, 120k, `n_action_steps=50` (resumed to 200k) | 2 s | 36% |
| 50 fps (`cups_v2_50fps`, same settings), 80k, `n_action_steps=100` | 2 s | 44% |

- **How much of each chunk to run matters:** a new chunk every 2 s re-plans often enough to recover from a missed
  grasp while still executing long, smooth stretches. The full 4 s chunk does worse.
- **The frame rate doesn't:** at the same 2 s between predictions, 25 fps and 50 fps are within noise. The 50 fps
  `eval_loss` is lower (0.29 against 0.39) only because a 100-step chunk spans 2 s instead of 4 s.
- **Training longer doesn't help:** from 100k to 200k, training L1 kept falling (0.061 → 0.045) while `eval_loss`
  stayed at 0.39 and the success rate did not rise. With ~100 demonstrations, more (or more varied) takes, or DAgger
  corrections in shared mode, are the next lever, not more steps.
- **`eval_loss` doesn't pick checkpoints:** it hardly moves between checkpoints whose success rates differ, so
  choose by rollout.
- **Failures:** usually a grasp that closes beside the cup, or a cup knocked over.

### Example: a second dataset (90 training episodes, harder task)

Same settings on a new set of 100 takes at 25 fps (90 train, 10 held out), with the newer `stack_cups` (other cups,
and the arm must retreat 25 cm before success counts), trained to 200k, `n_action_steps=50`, 50 episodes each:

| checkpoint | 20k | 40k | 60k | 80k | 100k | 120k | 140k | 160k | 180k | 200k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| success | 48% | 52% | 66% | 60% | 66% | 72% | 62% | 68% | 60% | 64% |

The 120k checkpoint reached **65% over 100 episodes**, and 57% when the same 100 were run again (GPU inference
isn't bit-exact: 20 of the 100 start layouts flipped between the runs), so about 61%. `n_action_steps=100` stayed well below (28%, 40%, 44% at
20k–60k). The rate rises until about 60k, then stays within noise while `eval_loss` sits at about 0.46. With fewer
takes and a harder task it still beat the first set (47%), so the takes themselves (here ~13 s each, all
successful) matter more than their number.

**Re-planning every step (same 120k checkpoint, 100 episodes):**

| Execution | success |
| --- | --- |
| `n_action_steps=50` (re-plan every 2 s) | 57% and 65% (two runs) |
| `n_action_steps=25` (every 1 s) | 56% |
| `n_action_steps=10` (every 0.4 s) | 21% |
| `n_action_steps=1` (newest chunk's first action, every step) | 0/19, stopped early |
| `temporal_ensemble_coeff=0.01` (every step, average of all overlapping chunks) | 44% |

- With `n_action_steps=1` the arm hovers above the cup and never closes the gripper. The first action of a fresh
  chunk copies the gripper's current state (in the demonstrations it switches on ~2 of ~330 frames), so a switch is
  always planned a few steps ahead and never executed. Ensembling the joints but taking the gripper from the newest
  chunk (`ensemble_gripper=false`) shows the same from the other side: the gripper closes and then never opens
  (0/31). Re-planning every 1-2 s keeps the switch inside the executed part of the chunk; at 0.4 s grasp failures
  already go from 13 to 45.
- Temporal ensembling moves 35% more smoothly but **stretches the gripper switch**: the gripper command is a step
  from open to closed, and averaging it with older chunks that still say "open" makes the close take ~0.7 s
  instead of ~0.08 s. The hand drifts while it closes, and grasp-phase failures went from 13 to 24. Placement
  failures (the main problem) stayed the same (30 vs 32).
- `ensemble_gripper=false` keeps the joints ensembled but takes the gripper from the newest chunk. The switch is
  sharp again, but it inherits the copying problem below and scored 0/31.
- Averaging with a coefficient of 0.01 weights ~100 chunks almost equally, so the joints also react slowly to what
  the newest observation shows.

**When a task's success check changes, re-run the rollouts.** An earlier `stack_cups` check counted a cup turned
clockwise about its own axis as tipped over, which made every rate above look 5–15 points lower. Old rollout files
replay with the check they were recorded with (each episode carries its own task), so re-scoring them needs the
current task (`Env(load_bundle(task))` + `set_state`).

Twenty episodes is a coarse measure: 9/20 and 12/20 are within noise of each other, and with 50 a rate near 50% is
only known to about ±14%. Use 50 or more to decide between close checkpoints. GPU inference isn't bit-exact, so
the same seed can end differently from run to run.

### Runner options (`LeRobotRunner`)

| Arg | |
| --- | --- |
| `checkpoint` | a run folder (uses `checkpoints/last`), one checkpoint folder, or its `pretrained_model` |
| `dataset` | the export it was trained on; default: read from the checkpoint's `train_config.json` |
| `device` | `cuda` when available, else `cpu` |
| `n_action_steps` | ACT executes this many actions of each predicted chunk before predicting again (default: the trained value, 100). Lower re-plans more often and reacts sooner to a missed grasp. |
| `temporal_ensemble_coeff` | ACT only: predict every step and execute the weighted average of all chunks that cover it (0.01 in the ACT paper). Sets `n_action_steps=1`. Slower: one full inference per frame. |
| `ensemble_gripper` | `false` leaves the gripper out of the average and takes it from the newest chunk, so an open/close switch stays a single step (default `true`). |

The runner works with any LeRobot policy type that `select_action` drives (ACT, Diffusion, ...), and with both
action layouts of an export: joint targets (`--action joint`, the default) or TCP poses (`--action ee`: per arm
`[x y z, 6D rotation]` in the world frame, then the grippers). Predicted TCP poses go through the same IK the
operator drives with (`policy.policy_targets`), then the safety filter. If the task was edited after the export, it
warns that the task version differs from the one it was trained on.

## Results
All datasets have a control frequency of 10Hz and use all three camera feeds.
All rollouts are run for a max duration of 20s.
Each policy is evaluated using 50 rollouts.

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| q     | 2s | 2s  | narrow | 80k  | 40% |
| q     | 2s | 2s  | narrow | 100k | 44% |
| q     | 2s | 2s  | narrow | 120k | 54% |
| q     | 2s | 2s  | narrow | 140k | 38% |
| q     | 2s | 2s  | narrow | 160k | 48% |
| q     | 2s | 2s  | narrow | 180k | 48% |
| q     | 2s | 2s  | narrow | 200k | 44% |
| q     | 2s | .5s | narrow | 120k | 28% |
| q     | 2s | 1s  | narrow | 120k | 52% |
| q     | 2s | 1.5s| narrow | 120k | 48% |
|       |    |     |        |      |     |
| q     | 2s | 2s  | wide   | 80k  | 18% |
| q     | 2s | 2s  | wide   | 100k | 32% |
| q     | 2s | 2s  | wide   | 120k | 36% |
| q     | 2s | 2s  | wide   | 140k | 32% |
| q     | 2s | 2s  | wide   | 160k | 26% |
|       |    |     |        |      |     |
| ee    | 2s | 2s  | wide   | 100k | 38% |
| ee    | 2s | 2s  | wide   | 120k | 44% |
| ee    | 2s | 2s  | wide   | 140k | 52% |
| ee    | 2s | 2s  | wide   | 160k | 38% |
| ee    | 2s | 2s  | wide   | 180k | 38% |
| ee    | 2s | .2s | wide   | 140k |  8% |
| ee    | 2s | .5s | wide   | 140k | 36% |
| ee    | 2s | 1s  | wide   | 140k | 54% |
|       |    |     |        |      |     |
| q+vel | 2s | 2s  | wide   | 100k | 22% |
| q+vel | 2s | 2s  | wide   | 120k | 14% |
| q+vel | 2s | 2s  | wide   | 140k | 20% |
| q+vel | 2s | 2s  | wide   | 160k | 16% |
| q+vel | 2s | 2s  | wide   | 180k | 14% |
| q+vel | 2s | 2s  | wide   | 200k | 24% |
| q+vel | 2s | .2s | wide   | 200k |  0% |
| q+vel | 2s | .5s | wide   | 200k | 18% |
| q+vel | 2s | 1s  | wide   | 200k | 32% |
|       |    |     |        |      |     |
| q     | 2s | 2s  | expert | 60k  | 12% |
| q     | 2s | 2s  | expert | 80k  | 12% |
| q     | 2s | 2s  | expert | 100k | 10% |
| q     | 2s | 2s  | expert | 120k | 12% |

## Reduced Observation Space
All datasets have a control frequency of 10Hz and use the left and wrist cameras
only.
All rollouts are run for a max duration of 20s.
Each policy is evaluated using 50 rollouts.

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| ee    | 1s | 1s  | narrow | 40k  | 60% |
| ee    | 1s | 1s  | narrow | 60k  | 64% |
| ee    | 1s | 1s  | narrow | 80k  | 74% |
| ee    | 1s | 1s  | narrow | 100k | 74% |
| ee    | 1s | 1s  | narrow | 120k | 68% |
| ee    | 1s | 1s  | narrow | 140k | 68% |
| ee    | 1s | 1s  | narrow | 160k | 74% |

Same setup but with left and right camera instead of wrist.
| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| ee    | 1s | 1s  | narrow | 40k  | 36% |
| ee    | 1s | 1s  | narrow | 60k  | 34% |
| ee    | 1s | 1s  | narrow | 80k  | 36% |
| ee    | 1s | 1s  | narrow | 100k | 56% |
| ee    | 1s | 1s  | narrow | 120k | 58% |
| ee    | 1s | 1s  | narrow | 140k | 60% |

Baseline: with all three cameras, everything else remains the same.
| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| ee    | 1s | 1s  | narrow | 40k  | 58% |
| ee    | 1s | 1s  | narrow | 60k  | 46% |
| ee    | 1s | 1s  | narrow | 80k  | 56% |
| ee    | 1s | 1s  | narrow | 100k | 62% |
| ee    | 1s | 1s  | narrow | 120k | 74% |
| ee    | 1s | 1s  | narrow | 140k | 64% |
| ee    | 1s | 1s  | narrow | 160k | 68% |

### Conclusion
Wrist camera is important, but one side camera seems to be sufficient.


## Emir's Results
Human demonstrations only (`cups_v2`, corrected takes excluded): 101 narrow-grasp and 92 wide-grasp episodes.
Each policy is evaluated using 50 rollouts with a max duration of 20s (same start layouts as above).
All results were measured with MuJoCo 4.0.1.

### Potentially best combinations
The five most promising recipes (50 rollouts, 20s), ranked by their best measured success. The failures of the
first run of each are broken down under "Failure reasons" below.

| # | Policy | Space | Infer | Execute | Dataset | Cameras | Freq | Best success | Other runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Diffusion | q | 1.6s | .8s | narrow + wide | left, right, wrist | 10Hz | **82%** (150k, 2nd run) | 80% at 200k; 74% at 150k |
| 2 | Diffusion | q | 1.6s | .8s | narrow + wide | left, wrist | 10Hz | **80%** (150k, 2nd run) | 74% at 150k |
| 3 | ACT | q | 1s | 1s | narrow | left, wrist | 25Hz | **68%** (40k) | 62% at 40k (2nd run) |
| 4 | Diffusion | q | 1.6s | .8s | narrow | left, right, wrist | 10Hz | **68%** (80k) | |
| 5 | ACT multicam | ee | 1s | 1s | narrow | left, right, wrist | 10Hz | **66%** (45k) | |

### Training setup

| Policy | Settings |
| --- | --- |
| ACT | ResNet-18 (ImageNet), `dim_model` 512, 4 encoder / 1 decoder layers, VAE with `kl_weight` 10, dropout 0.1, batch size 64, lr 5e-5 (backbone 5e-5), constant lr, no augmentation |
| ACT multicam | same as ACT, but one ResNet-18 per camera (`--policy.type=act_multicam`, `training/lerobot_policy_act_multicam`) |
| Diffusion | ResNet-18 (ImageNet), one encoder per camera, random crop 208×208, U-Net [512, 1024, 2048], 2 observation steps, DDIM with 10 inference steps (100 train steps), batch size 64, lr 1e-4, cosine schedule with 500 warm-up steps |

- **Datasets:** exported with `xrc export --exporter lerobot --tags narrow-grasp|wide-grasp`, images 224×224.
  "narrow + wide" is both exports merged (193 episodes).
- **Space:** `q` = joint state (7 joints + gripper width) and joint actions; `ee` = TCP pose + gripper width as state
  and TCP poses as actions (`--state gripper_width,ee_pose --action ee`, no joint angles); `ee → q` = TCP-pose
  state with joint actions.
- **2nd run:** the same checkpoint evaluated again on the same 50 layouts. Diffusion samples new noise for every
  prediction and GPU inference isn't bit-exact, so the same policy can land 8 points apart.

### Diffusion Policy
10Hz, left and wrist camera.

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| q     | 1.6s | .8s | narrow + wide | 100k | 64% |
| q     | 1.6s | .8s | narrow + wide | 125k | 70% |
| q     | 1.6s | .8s | narrow + wide | 150k | 74% |
| q     | 1.6s | .8s | narrow + wide | 150k (2nd run) | 80% |

10Hz, all three cameras.

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| q     | 1.6s | .8s | narrow + wide | 50k  | 68% |
| q     | 1.6s | .8s | narrow + wide | 75k  | 72% |
| q     | 1.6s | .8s | narrow + wide | 100k | 74% |
| q     | 1.6s | .4s | narrow + wide | 100k | 70% |
| q     | 1.6s | .8s | narrow + wide | 150k | 74% |
| q     | 1.6s | .8s | narrow + wide | 150k (2nd run) | **82%** |
| q     | 1.6s | .8s | narrow + wide | 200k | 80% |
|       |      |     |               |      |     |
| q     | 1.6s | .8s | narrow | 25k  | 54% |
| q     | 1.6s | .8s | narrow | 50k  | 54% |
| q     | 1.6s | .8s | narrow | 75k  | 52% |
| q     | 1.6s | .8s | narrow | 80k  | 68% |
| q     | 1.6s | .8s | narrow | 90k  | 56% |
| q     | 1.6s | .8s | narrow | 100k | 58% |

### ACT
10Hz, all three cameras.

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| q     | 1s | 1s  | narrow | 15k | 52% |
| q     | 1s | 1s  | narrow | 30k | 58% |
| q     | 1s | 1s  | narrow | 45k | 56% |
| q     | 1s | temporal ensembling 0.01 | narrow | 15k | 50% |
| q     | 2s | 1s  | narrow | 15k | 62% |
| q     | 2s | 2s  | narrow | 15k | 38% |
|       |    |     |        |     |     |
| q     | 1s | 1s  | wide   | 15k | 32% |
| q     | 1s | temporal ensembling 0.01 | wide | 15k | 34% |
| q     | 2s | 1s  | wide   | 15k | 34% |
| q     | 2s | 2s  | wide   | 15k | 24% |

10Hz, left and wrist camera.

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| q     | 1s | 1s  | narrow | 20k | 58% |
| q     | 1s | 1s  | narrow | 40k | 52% |
| q     | 1s | 1s  | narrow | 60k | 56% |
| q     | 1s | 1s  | narrow | 80k | 62% |

25Hz, left and wrist camera.

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| q     | 1s | 1s  | narrow | 20k | 58% |
| q     | 1s | 1s  | narrow | 40k | **68%** |
| q     | 1s | 1s  | narrow | 40k (2nd run) | 62% |
| q     | 1s | 1s  | narrow | 60k | 52% |
| q     | 1s | 1s  | narrow | 80k | 54% |
| q     | 1s | .5s | narrow | 40k | 56% |
| q     | 1s | temporal ensembling 0.01 | narrow | 40k | 54% |
|       |    |     |        |     |     |
| q     | 4s | 1s  | narrow | 20k | 64% |
| q     | 4s | 1s  | narrow | 30k | 54% |
| q     | 4s | 1s  | narrow | 40k | 66% |
| q     | 4s | 1s  | narrow | 50k | 60% |
| q     | 4s | 1s  | narrow | 60k | 58% |
| q     | 4s | 4s  | narrow | 40k | 30% |
| q     | 4s | 4s  | narrow | 60k | 32% |

Same, but batch size 8 and lr 1e-5.

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| q     | 1s | 1s  | narrow | 60k | 46% |
| q     | 1s | 1s  | narrow | 80k | 50% |

25Hz, left and right camera instead of wrist.

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| q     | 1s | 1s  | narrow | 30k | 46% |
| q     | 1s | 1s  | narrow | 40k | 40% |

ACT multicam (one ResNet per camera), 10Hz, all three cameras.

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| q     | 1s | 1s  | narrow | 15k  | 36% |
| q     | 1s | 1s  | narrow | 30k  | 40% |
| q     | 1s | 1s  | narrow | 45k  | 66% |
| q     | 1s | 1s  | narrow | 60k  | 60% |
| q     | 1s | 1s  | narrow | 75k  | 56% |
| q     | 1s | 1s  | narrow | 90k  | 56% |
|       |    |     |        |      |     |
| ee → q | 1s | 1s | narrow | 30k  | 52% |
| ee → q | 1s | 1s | narrow | 45k  | 46% |
|       |    |     |        |      |     |
| ee    | 1s | 1s  | narrow | 30k  | 66% |
| ee    | 1s | 1s  | narrow | 45k  | 66% |
| ee    | 1s | 1s  | narrow | 60k  | 60% |
| ee    | 1s | 1s  | narrow | 75k  | 58% |
| ee    | 1s | 1s  | narrow | 90k  | 64% |
| ee    | 1s | 1s  | narrow | 105k | 56% |
| ee    | 1s | 1s  | narrow | 120k | 54% |
| ee    | 1s | 1s  | narrow | 150k | 48% |

Same with ACT (one shared ResNet).

| Space | Infer | Execute | Dataset | Checkpoint | Success |
| --- | --- | --- | --- | --- | --- |
| ee    | 1s | 1s  | narrow | 15k | 66% |
| ee    | 1s | 1s  | narrow | 30k | 64% |
| ee    | 1s | 1s  | narrow | 45k | 58% |
| ee    | 1s | 1s  | narrow | 60k | 54% |

### Failure reasons
The first 50 rollouts of the five combinations above, in the same order and from the run listed as their best
success (20s limit), sorted by how each episode ended. Classified from the saved rollouts (`--save`) with
`outputs/scripts/classify_rollouts.py`, cut at 20s.

| Failure | Diffusion, n + w, 3 cams, 150k (2nd run) | Diffusion, n + w, left + wrist, 150k (2nd run) | ACT, narrow, 25Hz, left + wrist, 40k | Diffusion, narrow, 3 cams, 80k | ACT multicam, ee, narrow, 45k |
| --- | --- | --- | --- | --- | --- |
| grasp missed (red cup never lifted) | 2 | 3 | 7 | 4 | 8 |
| red cup knocked over before the grasp | 1 | 2 | 3 | 3 | 2 |
| green cup tipped over | 3 | 3 | 0 | 4 | 3 |
| red cup released on the rim / tilted | 0 | 1 | 1 | 1 | 1 |
| red cup dropped beside the green one | 0 | 0 | 4 | 1 | 0 |
| still holding the red cup at 20s | 1 | 0 | 1 | 3 | 1 |
| stacked, but only after 20s | 2 | 1 | 0 | 0 | 2 |
| **success** | **41 (82%)** | **40 (80%)** | **34 (68%)** | **34 (68%)** | **33 (66%)** |

Where the failures come from, as a share of each policy's failures:

| Share of the failures | Diffusion, n + w, 3 cams, 150k (2nd run) | Diffusion, n + w, left + wrist, 150k (2nd run) | ACT, narrow, 25Hz, left + wrist, 40k | Diffusion, narrow, 3 cams, 80k | ACT multicam, ee, narrow, 45k |
| --- | --- | --- | --- | --- | --- |
| **success rate** | **82%** (41/50) | **80%** (40/50) | **68%** (34/50) | **68%** (34/50) | **66%** (33/50) |
| Grasp (missed, or red cup knocked over) | 33% (3) | 50% (5) | 62% (10) | 44% (7) | 59% (10) |
| Placing (green cup tipped, red cup on the rim) | 33% (3) | 40% (4) | 6% (1) | 31% (5) | 24% (4) |
| Carrying / releasing (dropped beside, still holding) | 11% (1) | 0% (0) | 31% (5) | 25% (4) | 6% (1) |
| Too slow (stacked after 20s) | 22% (2) | 10% (1) | 0% (0) | 0% (0) | 12% (2) |
| **failures** | **9** (18%) | **10** (20%) | **16** (32%) | **16** (32%) | **17** (34%) |

ACT loses most of its episodes at the grasp (59–62% of its failures); at 25Hz another 31% come while carrying or
releasing. The two best Diffusion policies fail only 9–10 times in 50, spread over grasping, placing (the red cup
hits the green one, which tips over) and a few that stack only after 20s.

### Conclusion
Diffusion Policy on narrow + wide data reaches 74–82%, while no ACT setup got past 66–68%. Executing a whole 2s or
4s chunk is always worse than re-planning every 1s. For ACT, frame rate, horizon, one ResNet per camera, TCP-pose
actions and temporal ensembling made no clear difference; its best checkpoints come early (20–45k).


## Drive with it in VR

```bash
uv run xrc serve --policy xrcollect.policies.lerobot:LeRobotRunner \
  --policy-arg checkpoint=outputs/train/act_cups_v2_25fps/checkpoints/100000 --policy-arg n_action_steps=50 \
  --control shared
```

Or load it from the dashboard's Policy tab: ref `xrcollect.policies.lerobot:LeRobotRunner`, args
`{"checkpoint": "outputs/train/act_cups_v2_25fps/checkpoints/100000", "n_action_steps": 50}`. In shared mode the
policy drives until you press Grip. The steps you drive are recorded as operator steps, and the next export keeps
only those, so your corrections become new training data (DAgger).

## Share on the Hugging Face Hub

Log in once with a token that has write access (huggingface.co/settings/tokens), or through the browser:

```bash
uv run hf auth login
```

A dataset goes up with LeRobot's own upload, which also writes a dataset card and tags the LeRobot format version.
The repo name doesn't have to match the export's local `repo_id`:

```bash
uv run python -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset as D; \
  D('<user>/cups_v2_25fps', root='data/exports/cups_v2_25fps').push_to_hub(private=True)"
```

It uploads `data/`, `meta/`, `videos/` and `xrcollect_manifest.json` (the runner needs the manifest). Others then
load it with `LeRobotDataset('<user>/cups_v2_25fps')`. A trained model is the checkpoint's `pretrained_model`
folder:

```bash
uv run hf upload <user>/act_cups_v2_25fps \
  outputs/train/act_cups_v2_25fps/checkpoints/100000/pretrained_model --repo-type model --private
```

The runner takes local folders only: download a model with `uv run hf download <user>/act_cups_v2_25fps --local-dir
models/act_cups`, then pass `checkpoint=models/act_cups` and the export it was trained on, `dataset=<local export
folder>` (the path saved in its `train_config.json` is the trainer's).
`private` keeps either repo visible to you only; change it on the Hub when you want to publish.

## How the runner matches training

- **State:** built from `Env.observe()` with the same function the exporter uses
  (`export.base.observation_arrays`).
- **Images:** rendered by the same `CameraRenderer` (matte, no shadows, groups 0–2) at the export's size, as
  float RGB 0–1, channels first.
- **Normalization:** LeRobot's own pre/post-processors saved with the checkpoint normalize the inputs and
  un-normalize the actions.
- **Frame rate:** at 25 fps in a 50 Hz scene, the policy is asked every second control step and its action is held
  for both, the way the export paired each frame with the action that followed it.

To check this pipeline on your own checkpoint, set the sim to recorded training states and compare the runner's
first action with the exported one. The error should be close to the training `l1_loss`, or lower. For the
checkpoint above it was about 0.03 std per joint.

## Writing your own runner

Any class with `reset(env)` and `act(env) -> (joint targets, grippers 0..1)` works with both `xrc rollout` and
`xrc serve --policy`. With `layout = {"action": "ee", ...}`, `act` returns TCP poses `(n_arms, 7)` `[x y z qw qx qy
qz]` instead, and the platform solves the IK. See `xrcollect/policy.py` for the protocol and `xrcollect/policies/lerobot.py` as an example.
