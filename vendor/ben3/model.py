"""BEN3 inference core, adapted from Prama LLC's MIT-licensed src/ben3/model.py.

https://github.com/PramaLLC/BEN3/blob/4187bdda0c63b1d294a1d695f226b1ef683c4c8f/src/ben3/model.py
See LICENSE. Retains the DPT architecture, RGB preprocessing and mask resizing.
GiftHelperSuite supplies the local checkpoint and the outer autocast context.
No video I/O, model-hub requests, training or global precision settings.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DINOv3ViTConfig, DINOv3ViTModel


class BaseDPTSegmentation(nn.Module):

    def __init__(self, num_classes=1, num_outputs: int=3, encoder_name: str='facebook/dinov3-vitb16-pretrain-lvd1689m', features: int=256, out_channels: Optional[List[int]]=None, use_bn: bool=True, use_clstoken: bool=False):
        super().__init__()
        self.patch_size = 16
        self.encoder_name = encoder_name

        if encoder_name != 'facebook/dinov3-vitb16-pretrain-lvd1689m':
            raise ValueError(
                'This BEN3 checkpoint is built for facebook/dinov3-vitb16-pretrain-lvd1689m.'
            )

        encoder_config = DINOv3ViTConfig(
            patch_size=16,
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            hidden_act='gelu',
            attention_dropout=0.0,
            initializer_range=0.02,
            layer_norm_eps=1e-5,
            rope_theta=100.0,
            image_size=224,
            num_channels=3,
            query_bias=True,
            key_bias=False,
            value_bias=True,
            proj_bias=True,
            mlp_bias=True,
            layerscale_value=1.0,
            drop_path_rate=0.0,
            use_gated_mlp=False,
            num_register_tokens=4,
            pos_embed_shift=None,
            pos_embed_jitter=None,
            pos_embed_rescale=2.0,
        )
        self.encoder = DINOv3ViTModel(encoder_config)
        self.intermediate_layer_idx = {
            'facebook/dinov3-vitb16-pretrain-lvd1689m': [2, 5, 8, 11]
        }
        dim = self.encoder.config.hidden_size
        self.n_register_tokens = getattr(self.encoder.config, 'num_register_tokens', 4)
        out_channels = out_channels or [256, 512, 1024, 1024]
        self.seg_head = self._create_segmentation_head(
            nclass=num_classes,
            num_outputs=num_outputs,
            in_channels=dim,
            features=features,
            use_bn=use_bn,
            out_channels=out_channels,
            use_clstoken=use_clstoken,
            patch_size=self.patch_size,
        )

    def _create_segmentation_head(self, **kwargs):
        raise NotImplementedError

    def extract_intermediate_features(self, x):
        layer_indices = self.intermediate_layer_idx.get(self.encoder_name, [2, 5, 8, 11])
        outputs = self.encoder(pixel_values=x, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        features = []
        for layer_idx in layer_indices:
            hidden_state = hidden_states[layer_idx]
            if self.seg_head.use_clstoken:
                cls_token = hidden_state[:, 0]
                patch_tokens = hidden_state[:, 1 + self.n_register_tokens:]
                features.append((patch_tokens, cls_token))
            else:
                patch_tokens = hidden_state[:, 1 + self.n_register_tokens:]
                features.append((patch_tokens,))
        return features

class DPTSegmentation(BaseDPTSegmentation):

    def _create_segmentation_head(self, **kwargs):
        return DPTSegmentationHead(**kwargs)

    def forward(self, x):
        h, w = x.shape[-2:]
        features = self.extract_intermediate_features(x)
        patch_h, patch_w = (h // 16, w // 16)
        outputs = self.seg_head(features, patch_h, patch_w)
        return outputs

class BaseDPTSegmentationHead(nn.Module):

    def __init__(self, nclass, in_channels, num_outputs: int=3, features=256, use_bn=False, out_channels=[256, 512, 1024, 1024], use_clstoken=False, patch_size=16):
        super().__init__()
        self.nclass = nclass
        self.patch_size = patch_size
        self.use_clstoken = use_clstoken
        self._init_projections(in_channels, out_channels)
        self._init_resize_layers(out_channels)
        self._init_readout_projections(in_channels, use_clstoken)
        self._init_dpt_components(out_channels, features, use_bn)
        self._init_output_heads(features, num_outputs)

    def _init_projections(self, in_channels, out_channels):
        self.projects = nn.ModuleList([nn.Conv2d(in_channels, out_channel, kernel_size=1, stride=1, padding=0) for out_channel in out_channels])

    def _init_resize_layers(self, out_channels):
        self.resize_layers = nn.ModuleList([nn.ConvTranspose2d(out_channels[0], out_channels[0], kernel_size=4, stride=4, padding=0), nn.ConvTranspose2d(out_channels[1], out_channels[1], kernel_size=2, stride=2, padding=0), nn.Identity(), nn.Conv2d(out_channels[3], out_channels[3], kernel_size=3, stride=2, padding=1)])

    def _init_readout_projections(self, in_channels, use_clstoken):
        if use_clstoken:
            self.readout_projects = nn.ModuleList([nn.Sequential(nn.Linear(2 * in_channels, in_channels), nn.GELU()) for _ in range(4)])
        else:
            self.readout_projects = None

    def _init_dpt_components(self, out_channels, features, use_bn):
        self.scratch = _make_scratch(out_channels, features, groups=1, expand=False)
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)

    def _init_output_heads(self, features, num_outputs):
        self.mask_head = MultiMaskHead(features, num_outputs, inter_features=32)
        self.classifier_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(features, 64), nn.ReLU(True), nn.Linear(64, num_outputs))

    def process_encoder_features(self, out_features, patch_h, patch_w):
        processed_features = []
        for i, feature_tuple in enumerate(out_features):
            if self.use_clstoken:
                patch_tokens, cls_token = (feature_tuple[0], feature_tuple[1])
                readout = cls_token.unsqueeze(1).expand_as(patch_tokens)
                x = self.readout_projects[i](torch.cat((patch_tokens, readout), -1))
            else:
                patch_tokens = feature_tuple[0]
                x = patch_tokens
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], patch_h, patch_w)
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            processed_features.append(x)
        return processed_features

class DPTSegmentationHead(BaseDPTSegmentationHead):

    def forward(self, out_features, patch_h, patch_w):
        processed_features = self.process_encoder_features(out_features, patch_h, patch_w)
        layer_1_rn = self.scratch.layer1_rn(processed_features[0])
        layer_2_rn = self.scratch.layer2_rn(processed_features[1])
        layer_3_rn = self.scratch.layer3_rn(processed_features[2])
        layer_4_rn = self.scratch.layer4_rn(processed_features[3])
        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        aux_out = self.classifier_head(path_1)
        pred_masks = self.mask_head(path_1, (int(patch_h * self.patch_size), int(patch_w * self.patch_size)))
        return (pred_masks, aux_out)

def _make_scratch(in_shape, out_shape, groups=1, expand=False):
    scratch = nn.Module()
    out_shape1 = out_shape
    out_shape2 = out_shape
    out_shape3 = out_shape
    out_shape4 = out_shape if len(in_shape) >= 4 else None
    if expand:
        out_shape1 = out_shape
        out_shape2 = out_shape * 2
        out_shape3 = out_shape * 4
        out_shape4 = out_shape * 8 if len(in_shape) >= 4 else None
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape1, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape2, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape3, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    if len(in_shape) >= 4:
        scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape4, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    return scratch

class ResidualConvUnit(nn.Module):

    def __init__(self, features, activation, bn):
        super().__init__()
        self.bn = bn
        self.groups = 1
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True, groups=self.groups)
        if self.bn:
            self.bn1 = nn.BatchNorm2d(features)
            self.bn2 = nn.BatchNorm2d(features)
        self.activation = activation

    def forward(self, x):
        out = self.activation(x)
        out = self.conv1(out)
        if self.bn:
            out = self.bn1(out)
        out = self.activation(out)
        out = self.conv2(out)
        if self.bn:
            out = self.bn2(out)
        return out + x

class FeatureFusionBlock(nn.Module):

    def __init__(self, features, activation, deconv=False, bn=False, expand=False, align_corners=False, size=None):
        super().__init__()
        self.deconv = deconv
        self.align_corners = align_corners
        self.groups = 1
        self.expand = expand
        self.size = size
        out_features = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out_features, kernel_size=1, stride=1, padding=0, bias=True, groups=1)
        self.resConfUnit1 = ResidualConvUnit(features, activation, bn)
        self.resConfUnit2 = ResidualConvUnit(features, activation, bn)

    def forward(self, *xs, size=None):
        output = xs[0]
        if len(xs) == 2:
            res = self.resConfUnit1(xs[1])
            output = output + res
        output = self.resConfUnit2(output)
        if size is not None:
            modifier = {'size': size}
        elif self.size is not None:
            modifier = {'size': self.size}
        else:
            modifier = {'scale_factor': 2}
        output = F.interpolate(output, **modifier, mode='bilinear', align_corners=self.align_corners)
        output = self.out_conv(output)
        return output

def _make_fusion_block(features, use_bn, size=None):
    return FeatureFusionBlock(features, nn.ReLU(False), deconv=False, bn=use_bn, expand=False, align_corners=False, size=size)

class MultiMaskHead(nn.Module):

    def __init__(self, in_features: int, n_masks: int, inter_features: int=32):
        super().__init__()
        self.output_conv1 = nn.Conv2d(in_features, in_features // 2, kernel_size=3, stride=1, padding=1)
        self.upsample_2x = nn.Sequential(nn.ConvTranspose2d(in_features // 2, inter_features * 2, kernel_size=4, stride=2, padding=1), nn.ReLU(inplace=True), nn.Conv2d(inter_features * 2, inter_features * 2, kernel_size=3, padding=1), nn.ReLU(inplace=True))
        self.mask_heads = nn.ModuleList([nn.Sequential(nn.Conv2d(inter_features * 2, inter_features, kernel_size=3, stride=1, padding=1), nn.ReLU(inplace=True), nn.Conv2d(inter_features, 1, kernel_size=1, stride=1, padding=0)) for _ in range(n_masks)])

    def forward(self, x, target_size):
        feat = self.output_conv1(x)
        feat = self.upsample_2x(feat)
        feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False, antialias=False)
        masks = []
        for head in self.mask_heads:
            mask = head(feat)
            masks.append(mask)
        return torch.cat(masks, dim=1)


def _match_dinov3_keys(checkpoint, model):
    """Handle the DINOv3 wrapper added by Transformers 5 with strict loading."""
    expected = model.state_dict()
    for key in tuple(checkpoint):
        if key in expected or not key.startswith("encoder."):
            continue
        if key.startswith("encoder.model."):
            alternate = key.replace("encoder.model.", "encoder.", 1)
        else:
            alternate = key.replace("encoder.", "encoder.model.", 1)
        if alternate in expected and alternate not in checkpoint:
            checkpoint[alternate] = checkpoint.pop(key)
    return checkpoint


class BEN3:
    """Load a verified ben3.pth once. Precision is controlled by GiftBEN3Batch."""

    image_size = 1024

    def __init__(self, checkpoint_path, device):
        self.device = torch.device(device)
        # Only CPU initialization consumes random numbers. Restore the user's RNG.
        with torch.random.fork_rng(devices=[]):
            self.model = DPTSegmentation().float().eval()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(_match_dinov3_keys(checkpoint, self.model), strict=True)
        del checkpoint
        self.model.to(self.device)
        self._imagenet_mean = torch.tensor(
            [0.485, 0.456, 0.406], dtype=torch.float32, device=self.device
        ).view(1, 3, 1, 1)
        self._imagenet_std = torch.tensor(
            [0.229, 0.224, 0.225], dtype=torch.float32, device=self.device
        ).view(1, 3, 1, 1)

    def _rgb_arrays_to_tensor(
        self,
        images_rgb: Sequence[np.ndarray],
    ) -> torch.Tensor:
        if not images_rgb:
            raise ValueError("images_rgb cannot be empty")

        resized = []
        for image in images_rgb:
            if not isinstance(image, np.ndarray):
                raise TypeError("Each RGB image must be a numpy.ndarray")
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(
                    f"Expected RGB image [H,W,3], got {image.shape}"
                )

            resized.append(
                cv2.resize(
                    image,
                    (self.image_size, self.image_size),
                    interpolation=cv2.INTER_LANCZOS4,
                )
            )

        batch_np = np.stack(resized, axis=0)
        return (
            torch.from_numpy(batch_np)
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            .div_(255.0)
        )

    @staticmethod
    def _postprocess_batch_same_size(
        refined: torch.Tensor,
        output_hw: Tuple[int, int],
    ) -> np.ndarray:
        if refined.ndim == 3:
            refined = refined.unsqueeze(1)
        if refined.ndim != 4 or refined.shape[1] != 1:
            raise ValueError(
                f"Expected refined [B,1,H,W], got {tuple(refined.shape)}"
            )

        refined = F.interpolate(
            refined.float(),
            size=output_hw,
            mode="bilinear",
            align_corners=False,
        )

        return (
            refined[:, 0]
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .round_()
            .byte()
            .cpu()
            .numpy()
        )

    @torch.inference_mode()
    def forward(self, image_batch: torch.Tensor) -> torch.Tensor:
        images = image_batch.to(device=self.device, dtype=torch.float32, non_blocking=True)
        logits, scores = self.model((images - self._imagenet_mean) / self._imagenet_std)
        masks = torch.sigmoid(logits)
        rows = torch.arange(masks.shape[0], device=masks.device)
        return masks[rows, scores.argmax(dim=1)]

    def _predict_video_batch(
        self, frames_rgb: Sequence[np.ndarray], output_hw: Tuple[int, int]
    ) -> np.ndarray:
        batch = self._rgb_arrays_to_tensor(frames_rgb)
        return self._postprocess_batch_same_size(self.forward(batch), output_hw)
