# -*- coding: utf-8 -*-
"""
MindSpore models - VGG16 only (FCN migration pending).
Import: from torchfcn.models import vgg_mindspore
Usage: vgg_mindspore.VGG16(pretrained=True)
"""

from .vgg_mindspore import VGG16, VGG16Model

__all__ = ['VGG16', 'VGG16Model']
