from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("act_multicam")
@dataclass
class ACTMultiCamConfig(ACTConfig):
    """Same options as ACT. Each camera gets its own copy of `vision_backbone` (all start from the same
    pretrained weights) instead of sharing one."""
