import copy

from torch import nn

from lerobot.policies.act.modeling_act import ACT, ACTPolicy
from lerobot.utils.constants import OBS_IMAGES

from .configuration_act_multicam import ACTMultiCamConfig


class _FeatureMap(nn.Module):
    """Stands in for ACT's shared backbone: the images it gets are already feature maps."""

    def forward(self, x):
        return {"feature_map": x}


class ACTMultiCam(ACT):
    """ACT whose cameras each run through their own backbone (`backbones[i]` for `config.image_features[i]`).
    The features are computed first and handed to ACT's unchanged forward through a pass-through backbone."""

    def __init__(self, config: ACTMultiCamConfig) -> None:
        super().__init__(config)
        if config.image_features:
            self.backbones = nn.ModuleList(copy.deepcopy(self.backbone) for _ in config.image_features)
            self.backbone = _FeatureMap()

    def forward(self, batch):
        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = [bb(img)["feature_map"] for bb, img in zip(self.backbones, batch[OBS_IMAGES], strict=True)]
        return super().forward(batch)


class ACTMultiCamPolicy(ACTPolicy):
    """ACTPolicy with ACTMultiCam inside. Parameter names start with `model.backbones.`, so ACT's optimizer
    groups still give them `optimizer_lr_backbone`."""

    config_class = ACTMultiCamConfig
    name = "act_multicam"

    def __init__(self, config: ACTMultiCamConfig, **kwargs):
        super().__init__(config, **kwargs)
        self.model = ACTMultiCam(config)
