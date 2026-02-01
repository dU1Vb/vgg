# -*- coding: utf-8 -*-
"""
MindSpore implementation of VGG16.
Structure identical to PyTorch torchvision.models.vgg16 for FCN backbone compatibility.
"""

import os.path as osp

try:
    import mindspore as ms
    from mindspore import nn
except ImportError:
    raise ImportError("MindSpore is required. Install with: pip install mindspore")

# VGG16 config 'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M']
CFG = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M']


def _make_layers(cfg):
    """Build VGG16 features (Conv2d + ReLU + MaxPool2d) matching PyTorch structure."""
    layers = []
    in_channels = 3
    for v in cfg:
        if v == 'M':
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            # pad_mode='pad', padding=1 matches PyTorch Conv2d(..., padding=1)
            layers.append(nn.Conv2d(in_channels, v, kernel_size=3, pad_mode='pad', padding=1, has_bias=True))
            layers.append(nn.ReLU())
            in_channels = v
    return nn.SequentialCell(layers)


class VGG16Model(nn.Cell):
    """
    VGG16 network. Structure identical to torchvision.models.vgg16.
    Used as backbone for FCN models (FCN32s, FCN16s, FCN8s, FCN8sAtOnce).
    
    Attributes:
        features: SequentialCell of Conv2d, ReLU, MaxPool2d layers
        avgpool: AdaptiveAvgPool2d
        classifier: SequentialCell of Dense, ReLU, Dropout (fc6, fc7, fc8)
    """

    def __init__(self, num_classes=1000, dropout=0.5):
        super(VGG16Model, self).__init__()
        self.features = _make_layers(CFG)
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.flatten = nn.Flatten()
        self.classifier = nn.SequentialCell([
            nn.Dense(512 * 7 * 7, 4096),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Dense(4096, 4096),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Dense(4096, num_classes),
        ])
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights. He uniform for Conv2d, Normal for Dense."""
        for _, cell in self.cells_and_names():
            if isinstance(cell, nn.Conv2d):
                cell.weight.set_data(
                    ms.common.initializer.initializer(
                        'he_uniform',
                        cell.weight.shape, cell.weight.dtype))
                if cell.bias is not None:
                    cell.bias.set_data(
                        ms.common.initializer.initializer(0, cell.bias.shape, cell.bias.dtype))
            elif isinstance(cell, nn.Dense):
                cell.weight.set_data(
                    ms.common.initializer.initializer(
                        ms.common.initializer.Normal(sigma=0.01),
                        cell.weight.shape, cell.weight.dtype))
                if cell.bias is not None:
                    cell.bias.set_data(
                        ms.common.initializer.initializer(0, cell.bias.shape, cell.bias.dtype))

    def construct(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x


def VGG16(pretrained=False, pretrained_path=None, num_classes=1000):
    """
    Create VGG16 model. Interface matches original torchfcn.models.VGG16.
    
    Args:
        pretrained: If True, load pretrained weights
        pretrained_path: Path to MindSpore checkpoint (.ckpt) or converted weights.
                         If None and pretrained=True, uses default path.
        num_classes: Number of output classes (default 1000 for ImageNet, use 10 for CIFAR-10)
    
    Returns:
        VGG16 model with features and classifier attributes (for FCN copy_params)
    """
    model = VGG16Model(num_classes=num_classes)
    if pretrained:
        path = pretrained_path or _get_vgg16_pretrained_model_path()
        _load_checkpoint(model, path)
    return model


def VGG16_model(pretrained=False, pretrained_path=None):
    """Alias for VGG16()."""
    return VGG16(pretrained=pretrained, pretrained_path=pretrained_path)


def _get_vgg16_pretrained_model_path():
    """Return default path for pretrained VGG16 (MindSpore format)."""
    return osp.expanduser('~/data/models/mindspore/vgg16_from_caffe.ckpt')


def _load_checkpoint(model, ckpt_path):
    """Load MindSpore checkpoint into model."""
    if not osp.exists(ckpt_path):
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {ckpt_path}\n"
            "Please run convert_vgg_pytorch_to_mindspore.py to convert PyTorch weights, "
            "or download converted weights."
        )
    param_dict = ms.load_checkpoint(ckpt_path)
    ms.load_param_into_net(model, param_dict)
    return model


def convert_pytorch_to_mindspore(pytorch_path, mindspore_path):
    """
    Convert PyTorch VGG16 checkpoint to MindSpore format.
    Requires PyTorch to be installed.
    
    Args:
        pytorch_path: Path to PyTorch .pth file
        mindspore_path: Output path for MindSpore .ckpt file
    """
    try:
        import torch
    except ImportError:
        raise ImportError("PyTorch required for conversion. Install with: pip install torch")

    from mindspore import Tensor
    import numpy as np

    state_dict = torch.load(pytorch_path, map_location='cpu')
    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']

    # PyTorch -> MindSpore param name mapping
    # PyTorch: features.0.weight, features.0.bias, classifier.0.weight, classifier.0.bias
    # MindSpore: features.0.weight, features.0.bias, classifier.0.weight, classifier.0.bias
    param_list = []
    for name, value in state_dict.items():
        if 'num_batches_tracked' in name:
            continue
        np_val = value.numpy()
        # PyTorch Conv2d: (out_ch, in_ch, h, w) -> MindSpore: (out_ch, in_ch, h, w) - same
        # PyTorch Linear: (out_ch, in_ch) -> MindSpore Dense: (out_ch, in_ch) - same
        param_list.append({'name': name, 'data': Tensor(np_val)})

    ms.save_checkpoint(param_list, mindspore_path)
    print(f"Converted {len(param_list)} parameters to {mindspore_path}")
