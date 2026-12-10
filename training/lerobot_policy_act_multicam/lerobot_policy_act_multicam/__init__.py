"""ACT with one vision backbone per camera, as a LeRobot policy plugin (`--policy.type=act_multicam`).

LeRobot imports installed packages named `lerobot_policy_*` (`register_third_party_plugins`), which registers the
config below; `get_policy_class` and the processor factory then find the sibling `modeling_*` / `processor_*`
modules by naming convention. Everything else (options, losses, processors) is stock ACT.
"""

from .configuration_act_multicam import ACTMultiCamConfig

__all__ = ["ACTMultiCamConfig"]
