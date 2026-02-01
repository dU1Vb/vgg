#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Convert PyTorch VGG16 checkpoint to MindSpore format.
Use this to convert Caffe-pretrained VGG16 (.pth) for use with MindSpore VGG16.

Usage:
    python convert_vgg_pytorch_to_mindspore.py <pytorch_vgg16.pth> [output.ckpt]

Example (using fcn package to download):
    import fcn
    model_file = fcn.data.cached_download(
        url='http://drive.google.com/uc?id=1adDBTGY3GcEB_47dvcibajyzi872RAs3',
        path=osp.expanduser('~/data/models/pytorch/vgg16_from_caffe.pth'),
        md5='aa75b158f4181e7f6230029eb96c1b13',
    )
    python convert_vgg_pytorch_to_mindspore.py $model_file
"""

import argparse
import os.path as osp
import sys

sys.path.insert(0, osp.join(osp.dirname(__file__), '../..'))

try:
    import torch
except ImportError:
    print("PyTorch required for conversion. Install with: pip install torch")
    sys.exit(1)

try:
    import mindspore as ms
    from mindspore import Tensor
except ImportError:
    print("MindSpore required. Install with: pip install mindspore")
    sys.exit(1)


def convert(pytorch_path, mindspore_path):
    """Convert PyTorch VGG16 checkpoint to MindSpore format."""
    print('Loading PyTorch checkpoint from:', pytorch_path)
    try:
        state_dict = torch.load(pytorch_path, map_location='cpu', weights_only=False)
    except TypeError:
        state_dict = torch.load(pytorch_path, map_location='cpu')

    # Handle different save formats
    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']

    # Filter and convert parameters
    param_list = []
    for name, value in state_dict.items():
        if 'num_batches_tracked' in name:
            continue
        if hasattr(value, 'numpy'):
            np_val = value.numpy()
        else:
            np_val = value
        param_list.append({'name': name, 'data': Tensor(np_val)})

    # Ensure output directory exists
    out_dir = osp.dirname(mindspore_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ms.save_checkpoint(param_list, mindspore_path)
    print('Converted {} parameters to {}'.format(len(param_list), mindspore_path))


def main():
    parser = argparse.ArgumentParser(
        description='Convert PyTorch VGG16 checkpoint to MindSpore format'
    )
    parser.add_argument(
        'pytorch_path',
        help='Path to PyTorch .pth file (e.g. vgg16_from_caffe.pth)'
    )
    parser.add_argument(
        'mindspore_path',
        nargs='?',
        default=None,
        help='Output path for MindSpore .ckpt (default: same name with .ckpt)'
    )
    args = parser.parse_args()

    pytorch_path = osp.abspath(args.pytorch_path)
    if not osp.exists(pytorch_path):
        print('Error: PyTorch checkpoint not found:', pytorch_path)
        sys.exit(1)

    if args.mindspore_path:
        mindspore_path = osp.abspath(args.mindspore_path)
    else:
        base = osp.splitext(osp.basename(pytorch_path))[0]
        mindspore_path = osp.join(
            osp.dirname(pytorch_path),
            base.replace('_from_caffe', '_mindspore') + '.ckpt'
        )

    convert(pytorch_path, mindspore_path)


if __name__ == '__main__':
    main()
