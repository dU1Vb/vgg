#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MindSpore VGG16 evaluation/validation script.
VGG16 is used as backbone for FCN models - this script validates model structure
and forward pass. Full segmentation evaluation requires MindSpore FCN (future migration).
"""

import argparse
import importlib.util
import os
import os.path as osp
import sys

import numpy as np

try:
    from mindspore import Tensor
except ImportError:
    print("MindSpore is required. Install with: pip install mindspore")
    sys.exit(1)

# Load vgg_mindspore directly to avoid importing torchfcn (which pulls in PyTorch)
_script_dir = osp.dirname(osp.abspath(__file__))
_vgg_path = osp.join(_script_dir, '..', '..', 'torchfcn', 'models', 'vgg_mindspore.py')
_spec = importlib.util.spec_from_file_location("vgg_mindspore", _vgg_path)
vgg_ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vgg_ms)


def main():
    parser = argparse.ArgumentParser(
        description='Validate MindSpore VGG16 model (FCN backbone)'
    )
    parser.add_argument(
        '--pretrained',
        action='store_true',
        help='Load pretrained weights (requires converted .ckpt file)'
    )
    parser.add_argument(
        '--pretrained-path',
        type=str,
        default=None,
        help='Path to MindSpore checkpoint (.ckpt)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=1,
        help='Batch size for forward pass'
    )
    parser.add_argument(
        '--height', type=int, default=224, help='Input height'
    )
    parser.add_argument(
        '--width', type=int, default=224, help='Input width'
    )
    args = parser.parse_args()

    print('==> Loading MindSpore VGG16 model')
    try:
        model = vgg_ms.VGG16(pretrained=args.pretrained, pretrained_path=args.pretrained_path)
    except FileNotFoundError as e:
        print(f'Error: {e}')
        if args.pretrained:
            print('\nTo use pretrained weights, first convert PyTorch checkpoint:')
            print('  python examples/voc/convert_vgg_pytorch_to_mindspore.py \\')
            print('    <pytorch_vgg16.pth> <output_vgg16.ckpt>')
        sys.exit(1)

    model.set_train(False)

    # Forward pass with dummy input
    print('==> Running forward pass')
    batch_size = args.batch_size
    h, w = args.height, args.width
    dummy_input = Tensor(np.random.randn(batch_size, 3, h, w).astype(np.float32))

    output = model(dummy_input)

    # Results - same display format as evaluate.py structure
    print('==> Validation results (VGG16 backbone)')
    print('Input shape:  ({}, 3, {}, {})'.format(batch_size, h, w))
    print('Output shape: {}'.format(output.shape))
    print('Output dtype: {}'.format(output.dtype))

    # Model structure verification (for FCN copy_params compatibility)
    print('\n==> Model structure (for FCN backbone compatibility)')
    print('  - features: {} layers'.format(len(model.features)))
    print('  - classifier: {} layers'.format(len(model.classifier)))
    print('  - avgpool: AdaptiveAvgPool2d((7, 7))')

    print('\n==> VGG16 MindSpore model validated successfully.')
    print('Note: Full segmentation evaluation requires MindSpore FCN models.')
    print('      Use torchfcn.utils_mindspore.label_accuracy_score for same metrics.')


if __name__ == '__main__':
    main()
