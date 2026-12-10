"""The policy hook: how something other than the operator can drive the arms (policy rollouts, shared control /
DAgger). The platform never imports an ML library; a runner is loaded lazily from `module:Class` or
`path/to/file.py:Class` (config control.policy, `xrc serve --policy`, or the `load_policy` command).

    class MyRunner:
        name = "my-policy"
        layout = {"action": "joint", "action_names": [...]}   # optional: checked against the scene
        def __init__(self, env_info: dict, **args): ...
        def reset(self, env) -> None: ...          # a new episode, or the policy takes over again
        def act(self, env) -> tuple[np.ndarray, np.ndarray]: ...   # (targets, grippers (n,) 0..1)
        def close(self) -> None: ...

`layout["action"]` says what `act` returns (FeatureLayout.action of the dataset it was trained on):
  joint (default)  joint targets (n*J,); action_names = env_info["action_names"]
  ee               TCP poses (n, 7) [x y z qw qx qy qz], world frame; action_names = env_info["ee_action_names"].
                   The caller turns them into joint targets with the operator's IK (`policy_targets`), so a policy
                   trained on TCP poses runs through the same IK that made its demonstrations.

The runner renders its own cameras from the live state (scene.render.CameraRenderer on env.model / env.data): `act`
runs on the sim thread, the only thread that may touch them. Its targets go through the safety filter like the
operator's, and each step records who drove (`control/source`).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from xrcollect.task.loader import load_object


ACTIONS = ("joint", "ee")


class PolicyRunner(Protocol):
    name: str

    def reset(self, env) -> None: ...
    def act(self, env) -> tuple[np.ndarray, np.ndarray]: ...
    def close(self) -> None: ...


class LayoutMismatch(ValueError):
    pass


def env_info(env) -> dict:
    from xrcollect.export.base import FeatureLayout, action_names   # lazy: export pulls in audit, recorder, ...

    meta = {"arms": list(env.arms), "action_names": env.adapter.action_layout()}
    return {"task": env.task.name, "task_version": env.bundle.version, "arms": meta["arms"],
            "action_names": meta["action_names"], "ee_action_names": action_names(FeatureLayout(action="ee"), meta),
            "camera_names": env.camera_names, "control_hz": env.control_hz, "objects": list(env.objects)}


def action_kind(runner) -> str:
    """What the runner's `act` returns: "joint" or "ee" (see the module docstring)."""
    kind = (getattr(runner, "layout", None) or {}).get("action", "joint")
    if kind not in ACTIONS:
        raise LayoutMismatch(f"unknown policy action {kind!r}; known: {', '.join(ACTIONS)}")
    return kind


def policy_targets(runner, env, ik) -> tuple[np.ndarray, np.ndarray]:
    """One policy step as joint targets and grippers, for whoever drives with it (runtime, rollout). An `ee`
    runner's TCP poses go through `ik` (an `ik.ArmIK` tracking the arms, as for the operator)."""
    targets, grippers = runner.act(env)
    targets, grippers = np.asarray(targets, float), np.array(grippers, float)
    if action_kind(runner) == "ee":
        for a, pose in zip(env.arms, targets.reshape(len(env.arms), 7)):
            ik.set_target(a, pose[:3], pose[3:7])
        ik.follow(env.arm_q)
        targets = ik.solve()
    return targets, grippers


def load_policy(ref: str, env, **args) -> PolicyRunner:
    """Build a runner and refuse one whose declared layout doesn't match the scene."""
    info = env_info(env)
    runner = load_object(ref)(info, **args)
    layout = getattr(runner, "layout", None) or {}
    have = info["ee_action_names" if action_kind(runner) == "ee" else "action_names"]
    want = layout.get("action_names")
    if want is not None and list(want) != have:
        raise LayoutMismatch(f"the policy was trained for actions {list(want)}, the scene has {have}")
    missing = [c for c in layout.get("cameras", []) if c not in info["camera_names"]]
    if missing:
        raise LayoutMismatch(f"the policy needs cameras {missing}; the scene has {info['camera_names']}")
    if not hasattr(runner, "name"):
        runner.name = ref.rsplit(":", 1)[-1]
    return runner


class HoldRunner:
    """A trivial runner for tests and for trying shared control without a model: it holds the arms where they were
    when it took over and keeps the grippers open, or follows a fixed sine if `wiggle` is set. action="joint":
    the sine is on each arm's first joint [rad]; action="ee": it holds TCP poses and the sine is on their z [m]."""

    def __init__(self, env_info: dict, wiggle: float = 0.0, action: str = "joint", **_):
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {action!r}")
        self.name = "hold"
        self.layout = {"action": action,
                       "action_names": env_info["ee_action_names" if action == "ee" else "action_names"]}
        self.wiggle = float(wiggle)
        self.x0: np.ndarray | None = None
        self.t = 0
        self.n_arms = len(env_info["arms"])
        self.hz = env_info["control_hz"]

    def reset(self, env) -> None:
        self.x0 = env.tcp_poses() if self.layout["action"] == "ee" else env.arm_q
        self.t = 0

    def act(self, env) -> tuple[np.ndarray, np.ndarray]:
        self.t += 1
        x = self.x0.copy()
        if self.wiggle:
            offset = self.wiggle * np.sin(2 * np.pi * self.t / self.hz / 4)
            if self.layout["action"] == "ee":
                x[:, 2] += offset
            else:
                x[::env.b.n_joints] += offset
        return x, np.ones(self.n_arms)

    def close(self) -> None:
        pass
