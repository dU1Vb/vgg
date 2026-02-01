# -*- coding: utf-8 -*-
"""
MindSpore FCN evaluation utilities.
Identical to torchfcn.utils for segmentation metrics - framework agnostic (NumPy).
Ensures evaluation method and result display format are consistent with original.
"""

import numpy as np


def _fast_hist(label_true, label_pred, n_class):
    """Compute confusion matrix for one image."""
    mask = (label_true >= 0) & (label_true < n_class)
    hist = np.bincount(
        n_class * label_true[mask].astype(int) +
        label_pred[mask], minlength=n_class ** 2).reshape(n_class, n_class)
    return hist


def label_accuracy_score(label_trues, label_preds, n_class):
    """Returns accuracy score evaluation result.
    Same as torchfcn.utils.label_accuracy_score - identical metrics and format.

    Returns:
        acc: Overall accuracy (pixel accuracy)
        acc_cls: Mean accuracy (per-class accuracy)
        mean_iu: Mean Intersection over Union (mIoU)
        fwavacc: Frequency weighted accuracy

    Display format (consistent with original evaluate.py):
        Accuracy: {acc}
        Accuracy Class: {acc_cls}
        Mean IU: {mean_iu}
        FWAV Accuracy: {fwavacc}
    """
    hist = np.zeros((n_class, n_class))
    for lt, lp in zip(label_trues, label_preds):
        hist += _fast_hist(lt.flatten(), lp.flatten(), n_class)
    acc = np.diag(hist).sum() / hist.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        acc_cls = np.diag(hist) / hist.sum(axis=1)
    acc_cls = np.nanmean(acc_cls)
    with np.errstate(divide='ignore', invalid='ignore'):
        iu = np.diag(hist) / (
            hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist)
        )
    mean_iu = np.nanmean(iu)
    freq = hist.sum(axis=1) / hist.sum()
    fwavacc = (freq[freq > 0] * iu[freq > 0]).sum()
    return acc, acc_cls, mean_iu, fwavacc
