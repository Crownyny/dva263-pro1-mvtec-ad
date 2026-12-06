import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Sequence, Tuple


class DeepFeatureExtractor(nn.Module):
    """
    Feature extractor based on a frozen WideResNet-50-2.

    Supports configurable intermediate layers and multi-scale extraction.
    For each scale, layer feature maps are resized to the base grid of the
    first requested layer, concatenated along channels, and optionally
    smoothed with neighborhood average pooling.
    """

    LAYER_CHANNELS = {
        "layer1": 256,
        "layer2": 512,
        "layer3": 1024,
        "layer4": 2048,
    }

    def __init__(
        self,
        device: torch.device,
        use_neighborhood_pooling: bool = True,
        layers: Sequence[str] = ("layer2", "layer3"),
        scales: Sequence[float] = (1.0,),
    ):
        super().__init__()
        self.device = device
        self.use_neighborhood_pooling = use_neighborhood_pooling
        self.layers = tuple(layers)
        self.scales = tuple(float(scale) for scale in scales)

        for layer in self.layers:
            if layer not in self.LAYER_CHANNELS:
                raise ValueError(f"Unsupported layer: {layer}")

        self.output_dim = (
            sum(self.LAYER_CHANNELS[layer] for layer in self.layers)
            * len(self.scales)
        )

        # Load pre-trained WideResNet-50-2.
        weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        backbone = models.wide_resnet50_2(weights=weights)

        # Freeze backbone parameters.
        for param in backbone.parameters():
            param.requires_grad = False
        backbone.eval()
        self.backbone = backbone.to(self.device)

        # Storage for hooked activations.
        self.features = {}
        self._register_hooks()

        # Neighborhood average pooling (aggregates 3x3 patch context).
        if self.use_neighborhood_pooling:
            self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

    def _register_hooks(self):
        def get_hook(layer_name: str):
            def hook(module, input, output):
                self.features[layer_name] = output
            return hook

        for layer_name in self.layers:
            module = getattr(self.backbone, layer_name)
            module.register_forward_hook(get_hook(layer_name))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, 3, H, W).

        Returns:
            Tensor of shape (B, num_patches, output_dim).
        """
        x = x.to(self.device)
        scale_maps = []
        target_hw = None

        for scale in self.scales:
            if scale == 1.0:
                x_scaled = x
            else:
                x_scaled = F.interpolate(
                    x,
                    scale_factor=scale,
                    mode="bilinear",
                    align_corners=False,
                )

            self.features.clear()
            _ = self.backbone(x_scaled)

            base_hw = self.features[self.layers[0]].shape[-2:]
            layer_maps = []
            for layer_name in self.layers:
                feature = self.features[layer_name]
                if feature.shape[-2:] != base_hw:
                    feature = F.interpolate(
                        feature,
                        size=base_hw,
                        mode="bilinear",
                        align_corners=False,
                    )
                layer_maps.append(feature)

            scale_map = torch.cat(layer_maps, dim=1)
            if target_hw is None:
                target_hw = scale_map.shape[-2:]
            elif scale_map.shape[-2:] != target_hw:
                scale_map = F.interpolate(
                    scale_map,
                    size=target_hw,
                    mode="bilinear",
                    align_corners=False,
                )
            scale_maps.append(scale_map)

        patch_maps = torch.cat(scale_maps, dim=1)  # (B, C, H, W)

        if self.use_neighborhood_pooling:
            patch_maps = self.avg_pool(patch_maps)

        B, C, H, W = patch_maps.shape
        return patch_maps.permute(0, 2, 3, 1).reshape(B, H * W, C)
