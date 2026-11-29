"""The stacking cup of mujoco_scenes (cups/cup_nontextured.stl) at a given scale, as plain object data.

stack_cup.stl is that mesh moved so the body frame is the centre of the cup bottom (the original sits off-centre;
its axis is vertical within 0.2 deg). It is the visual. MuJoCo only collides convex shapes, so collision follows
the measured profile instead: a solid disc for foot and floor, then rings of thin boxes for the slightly
flared wall and the rolled lip, so a smaller cup slides into a bigger one and stands on its floor.
"""

import numpy as np

# Profile of the unscaled mesh, metres: foot and floor up to FLOOR_Z, wall outer radius WALL_R0 at FLOOR_Z to
# WALL_R1 at LIP_Z, rolled lip from LIP_Z to the top out to LIP_R.
FOOT_R, FLOOR_Z = 0.0220, 0.0080
WALL_R0, WALL_R1, WALL_T = 0.0250, 0.0262, 0.0018
LIP_Z, TOP_Z, LIP_R = 0.0610, 0.0640, 0.0304


def _quat_mul(a, b) -> list[float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw]


def _ring(r0: float, r1: float, z0: float, z1: float, thickness: float, n: int) -> list[dict]:
    """n boxes around z whose outer faces run from radius r0 at z0 to r1 at z1."""
    tilt = np.arctan2(r1 - r0, z1 - z0)
    slant = float(np.hypot(r1 - r0, z1 - z0))
    mid = (r0 + r1) / 2 - thickness / 2
    half_width = float(max(r0, r1) * np.tan(np.pi / n) * 1.05)  # neighbours overlap a little
    out = []
    for i in range(n):
        a = 2 * np.pi * i / n
        q = _quat_mul([np.cos(a / 2), 0, 0, np.sin(a / 2)], [np.cos(tilt / 2), 0, np.sin(tilt / 2), 0])
        out.append({"type": "box", "size": [thickness / 2, half_width, slant / 2],
                    "pos": [float(mid * np.cos(a)), float(mid * np.sin(a)), (z0 + z1) / 2],
                    "quat": [float(v) for v in q], "hidden": True})
    return out


def stack_cup(scale: list[float], n_wall: int = 24) -> dict:
    """scale: [x, y, z] of the mesh as in generated_cups/generated_4_cups_CAPSULES.xml (x and y equal)."""
    sxy, sz = float(scale[0]), float(scale[2])
    geoms = [{"type": "mesh", "mesh": "visual", "visual": True},
             {"type": "cylinder", "size": [FOOT_R * sxy, FLOOR_Z * sz / 2], "pos": [0, 0, FLOOR_Z * sz / 2],
              "hidden": True}]
    geoms += _ring(WALL_R0 * sxy, WALL_R1 * sxy, FLOOR_Z * sz, LIP_Z * sz, WALL_T * sxy, n_wall)
    geoms += _ring(LIP_R * sxy, LIP_R * sxy, LIP_Z * sz, TOP_Z * sz, (LIP_R - WALL_R1) * sxy, n_wall)
    return {"shape": "cup", "size": [2 * LIP_R * sxy, 2 * LIP_R * sxy, TOP_Z * sz],
            "meshes": {"visual": {"file": "stack_cup.stl", "scale": [sxy, sxy, sz]}}, "geoms": geoms}
