from lerobot.policies.act.processor_act import make_act_pre_post_processors

from .configuration_act_multicam import ACTMultiCamConfig


def make_act_multicam_pre_post_processors(config: ACTMultiCamConfig, dataset_stats=None):
    """ACT's processors: normalization and device handling don't depend on the backbones."""
    return make_act_pre_post_processors(config, dataset_stats=dataset_stats)
