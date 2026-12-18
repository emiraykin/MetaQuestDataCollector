"""A LeRobot checkpoint as a PolicyRunner (needs `uv sync --extra lerobot`). All LeRobot API used at run time lives
in this file, like `export/lerobot.py` holds the export side.

    uv run xrc serve --policy xrcollect.policies.lerobot:LeRobotRunner \\
        --policy-arg checkpoint=outputs/train/act_cups_v2_25fps --control shared
    uv run xrc rollout xrcollect.policies.lerobot:LeRobotRunner \\
        --policy-arg checkpoint=outputs/train/act_cups_v2_25fps/checkpoints/040000 --n 20

`checkpoint` is a training run (uses checkpoints/last), one checkpoint folder, or its `pretrained_model`. The input
is built like the export the policy was trained on (its manifest, found through the checkpoint's train_config):
the same state channels (`export.base.observation_arrays`), the same cameras rendered the same way
(`CameraRenderer`), at the dataset's frame rate. A 25 fps dataset in a 50 Hz scene asks the policy every second
control step and holds its action in between, the way the export paired frames with actions. Works for any
LeRobot policy type that `select_action` drives (ACT, Diffusion, ...), not only ACT, and for both action layouts
of an export: joint targets, or TCP poses (`xrc export --action ee`), which the platform turns into joint targets
with the operator's IK (`policy.policy_targets`). `delay` needs `predict_action_chunk` (ACT and Diffusion have it).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from xrcollect.config import rooted
from xrcollect.policy import PolicyRunner
from xrcollect.embodiment.base import split_action
from xrcollect.export.base import FeatureLayout, observation_arrays, read_manifest, split_ee_action

log = logging.getLogger(__name__)


def model_dir(checkpoint: str | Path) -> Path:
    """The `pretrained_model` folder of a run, a checkpoint,
    or the folder itself."""
    p = rooted(str(checkpoint))
    for cand in (p, p / "pretrained_model", p / "checkpoints" / "last" / "pretrained_model"):
        if (cand / "config.json").exists() and (cand / "model.safetensors").exists():
            return cand
    raise FileNotFoundError(
        f"no LeRobot checkpoint (config.json + model.safetensors) at {p},"
        + f"{p}/pretrained_model or {p}/checkpoints/last/pretrained_model"
    )


def dataset_root(model: Path, dataset: str | None = None) -> Path:
    if dataset is not None:
        return rooted(dataset)
    train_cfg = model / "train_config.json"
    root = json.loads(train_cfg.read_text())["dataset"].get("root") if train_cfg.exists() else None
    if not root:
        raise FileNotFoundError(f"{model} names no local dataset; pass dataset=<export folder>")
    return rooted(root)


class LeRobotRunner(PolicyRunner):
    def __init__(
        self,
        env_info: dict,
        checkpoint: str,
        dataset: str | None = None,
        device: str | None = None,
        n_action_steps: int | None = None,
        temporal_ensemble_coeff: float | None = None,
        delay: int = 0,
        **_,
    ):
        """checkpoint: see the module docstring. dataset: the export it was trained on (default: from its
        train_config). device: cuda when available. n_action_steps: actions executed per prediction (ACT: up
        to chunk_size; fewer re-plans more often). temporal_ensemble_coeff: ACT only; predict a chunk every frame and
        execute the weighted mean of all chunks that cover it (weights exp(-coeff * age), oldest first; 0.01 as in
        the ACT paper). Implies n_action_steps=1. Consecutive chunks often disagree where they meet, so re-planning
        often without it makes the arm dither. delay: simulated inference latency in policy frames (1/fps each), as
        on a real robot: a chunk planned from the frame-t image takes over only at t + delay, from its entry `delay`;
        until then the previous chunk keeps playing. Re-plans stay every n_action_steps frames. The sim still waits
        for the GPU, so a run is reproducible whatever the GPU's speed."""
        try:
            import torch
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies import make_pre_post_processors
            from lerobot.policies.factory import get_policy_class
            from lerobot.utils.import_utils import register_third_party_plugins
        except ImportError as e:
            raise RuntimeError("the LeRobot runner needs the lerobot package: uv sync --extra lerobot") from e

        register_third_party_plugins()  # policy types from installed lerobot_policy_* packages (act_multicam)
        self.torch = torch
        model = model_dir(checkpoint)
        manifest = read_manifest(dataset_root(model, dataset))
        self.fl = FeatureLayout(**manifest["layout"])
        if self.fl.action not in ("joint", "ee"):
            raise ValueError(f"{model}: trained on {self.fl.action!r} actions; this runner knows joint and ee")
        if env_info["task_version"] not in manifest.get("task_versions", [env_info["task_version"]]):
            log.warning(
                "%s was trained on task versions %s; the scene is %s (edited since?)",
                model,
                manifest["task_versions"],
                env_info["task_version"],
            )
        self.cameras = list(manifest["cameras"])
        self.fps = int(manifest["fps"])
        hz = int(env_info["control_hz"])
        if hz % self.fps:
            raise ValueError(f"the policy runs at {self.fps} fps, which does not divide the scene's {hz} Hz")
        self.stride = hz // self.fps
        self.layout = {"action": self.fl.action, "action_names": manifest["names"]["action"], "cameras": self.cameras}
        ckpt = model.parent if model.name == "pretrained_model" else model  # <run>/checkpoints/<step>
        self.name = f"{ckpt.parent.parent.name}@{ckpt.name}" if ckpt.parent.name == "checkpoints" else ckpt.name
        self.n_arms = len(env_info["arms"])
        self.n_joints = len(manifest["names"]["action"]) // self.n_arms - 1  # joint layout only

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = PreTrainedConfig.from_pretrained(model)
        cfg.device = device
        if n_action_steps is not None:
            cfg.n_action_steps = int(n_action_steps)
        if temporal_ensemble_coeff is not None:   # read when the policy is built, so set before from_pretrained
            if not hasattr(cfg, "temporal_ensemble_coeff"):
                raise ValueError(f"temporal_ensemble_coeff: {cfg.type} policies have no temporal ensembling (ACT only)")
            if n_action_steps is not None and int(n_action_steps) != 1:
                raise ValueError("temporal_ensemble_coeff needs n_action_steps=1: the policy predicts every frame")
            cfg.temporal_ensemble_coeff = float(temporal_ensemble_coeff)
            cfg.n_action_steps = 1
        self.delay, self.n_action_steps = int(delay), int(cfg.n_action_steps)
        self.horizon = getattr(cfg, "chunk_size", None) or getattr(cfg, "horizon", None)
        if self.delay and temporal_ensemble_coeff is not None:
            raise ValueError("delay and temporal_ensemble_coeff don't combine: the ensemble runs inside select_action")
        if self.delay and (self.horizon is None or self.n_action_steps + self.delay > self.horizon):
            raise ValueError(f"delay {self.delay} + n_action_steps {self.n_action_steps} must fit in the "
                             f"predicted chunk ({self.horizon} actions)")
        self.policy = get_policy_class(cfg.type).from_pretrained(model, config=cfg)
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=str(model), preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.instruction = ""
        self.renderer = self.renderer_model = None
        self.t = 0
        self.action: np.ndarray | None = None
        self.frame, self.chunk, self.pending = 0, None, None  # delay > 0: (chunk, frame it was planned at)
        self.planned = self.applied = 0  # frame whose image made the running chunk; frame it took over

    def reset(self, env) -> None:
        if self.renderer is None or self.renderer_model is not env.model:  # the runtime may switch scenes
            from xrcollect.scene.render import CameraRenderer

            if self.renderer is not None:
                self.renderer.close()
            self.renderer = CameraRenderer(env.model, *self.fl.image_size, self.cameras) if self.cameras else None
            self.renderer_model = env.model
        self.policy.reset()
        self.pre.reset()
        self.post.reset()
        self.instruction = env.task.instruction
        self.t, self.action = 0, None
        self.frame, self.chunk, self.pending = 0, None, None
        self.planned = self.applied = 0

    def act(self, env) -> tuple[np.ndarray, np.ndarray]:
        if self.action is None or self.t % self.stride == 0:
            self.action = self.predict(env)
        self.t += 1
        if self.fl.action == "ee":
            poses, grip = split_ee_action(self.action, self.n_arms)
            return poses, np.clip(grip, 0.0, 1.0)
        q, grip = split_action(self.action, self.n_joints)
        return q, np.clip(grip, 0.0, 1.0)

    def predict(self, env) -> np.ndarray:
        if self.delay:
            return self.predict_delayed(env)
        f = self.frame
        self.frame += 1
        if f % self.n_action_steps == 0:  # select_action's queue runs dry: it plans from this frame's image
            self.planned = self.applied = f
        with self.torch.inference_mode():
            action = self.post(self.policy.select_action(self.pre(self.batch(env))))
        return action.squeeze(0).float().cpu().numpy().astype(np.float64)

    def predict_delayed(self, env) -> np.ndarray:
        """One policy frame with `delay`: plan every n_action_steps frames, switch `delay` frames later."""
        f = self.frame
        self.frame += 1
        if f % self.n_action_steps == 0:
            with self.torch.inference_mode():
                chunk = self.policy.predict_action_chunk(self.pre(self.batch(env)))
                chunk = self.post(chunk)[0].float().cpu().numpy().astype(np.float64)  # (horizon, action dim)
            if self.chunk is None:  # the first plan starts at once: the robot waits for it at rest
                self.chunk, self.applied = (chunk, f), f
            else:
                self.pending = (chunk, f)
        if self.pending is not None and f >= self.pending[1] + self.delay:
            self.chunk, self.pending, self.applied = self.pending, None, f
        chunk, self.planned = self.chunk
        return chunk[f - self.planned]

    def overlay(self) -> list[tuple[str, str, str]]:
        """(label, text, kind) rows on the chunk being executed, for `xrc rollout` viewer and videos.
        kind: "" plain, "busy" a chunk is being computed, "new" a chunk just took over."""
        f = max(self.frame - 1, 0)  # the frame whose action is running
        n = self.n_action_steps
        rows = [("frame", f"{f}  ({self.fps} fps)", ""),
                ("chunk", f"from frame {self.planned}, entry {f - self.planned} of {self.horizon or '?'}", ""),
                ("next image", f"frame {(f // n + 1) * n} (in {(f // n + 1) * n - f})", "")]
        if self.pending is not None:
            p = self.pending[1]
            rows.append(("CALCULATING", f"chunk from frame {p}, applies at {p + self.delay} "
                                        f"(in {p + self.delay - f})", "busy"))
        elif f - self.applied < max(self.fps // 2, 1):
            how = (f"from entry {self.delay}, {self.delay} stale skipped" if self.delay and self.applied
                   else "at once, the sim waited")
            rows.append(("APPLIED", f"chunk from frame {self.planned}, {how}", "new"))
        return rows

    def batch(self, env) -> dict:
        torch = self.torch
        obs = {k: np.asarray(v)[None] for k, v in env.observe().items()}
        arrays = observation_arrays(obs, self.fl, 1)
        batch = {"observation.state": torch.from_numpy(arrays["state"][0].astype(np.float32)), "task": self.instruction}
        if "env_state" in arrays:
            batch["observation.environment_state"] = torch.from_numpy(arrays["env_state"][0].astype(np.float32))
        if self.renderer is not None:
            for cam, img in self.renderer.render(env.data).items():  # HWC uint8 -> CHW float 0..1, as training
                batch[f"observation.images.{cam}"] = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        return batch

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
