#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train MindSpore VGG16 on CIFAR-10 dataset.
Uses MindSpore built-in Cifar10Dataset.
"""

import argparse
import importlib.util
import os
import os.path as osp
import sys
import urllib.request
import tarfile

# Load vgg_mindspore directly to avoid importing torchfcn (PyTorch)
# Must register in sys.modules so MindSpore can resolve the module during graph compilation
_script_dir = osp.dirname(osp.abspath(__file__))
_vgg_path = osp.join(_script_dir, '..', '..', 'torchfcn', 'models', 'vgg_mindspore.py')
_spec = importlib.util.spec_from_file_location("vgg_mindspore", _vgg_path)
vgg_ms = importlib.util.module_from_spec(_spec)
sys.modules['vgg_mindspore'] = vgg_ms  # Register for MindSpore graph compilation
_spec.loader.exec_module(vgg_ms)

try:
    import mindspore as ms
    from mindspore import nn
    from mindspore.train import Model, LossMonitor, TimeMonitor, CheckpointConfig, ModelCheckpoint
    import mindspore.dataset as ds
    try:
        from mindspore.dataset.vision import Resize, Normalize, HWC2CHW
    except ImportError:
        # Fallback for older MindSpore versions
        import mindspore.dataset.vision as vision
        Resize = vision.Resize
        Normalize = vision.Normalize
        HWC2CHW = vision.HWC2CHW
except ImportError:
    print("MindSpore is required. Install with: pip install mindspore")
    sys.exit(1)

# CIFAR-10 binary download URL (MindSpore official)
CIFAR10_BINARY_URL = "https://mindspore-website.obs.cn-north-4.myhuaweicloud.com/notebook/datasets/cifar-10-binary.tar.gz"
# Alternative: https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz


def download_cifar10(data_dir):
    """Download and extract CIFAR-10 binary dataset if not exists."""
    os.makedirs(data_dir, exist_ok=True)
    tar_path = osp.join(data_dir, 'cifar-10-binary.tar.gz')
    extract_dir = data_dir

    if osp.exists(osp.join(data_dir, 'cifar-10-batches-bin', 'data_batch_1.bin')):
        return osp.join(data_dir, 'cifar-10-batches-bin')

    print('==> Downloading CIFAR-10 binary dataset...')
    try:
        urllib.request.urlretrieve(CIFAR10_BINARY_URL, tar_path)
    except Exception as e:
        print(f'Failed to download from MindSpore OBS: {e}')
        print('Trying alternative URL...')
        alt_url = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
        try:
            urllib.request.urlretrieve(alt_url, tar_path)
        except Exception as e2:
            raise RuntimeError(
                f'Failed to download CIFAR-10. Please manually download from:\n'
                f'  {CIFAR10_BINARY_URL}\n'
                f'or {alt_url}\n'
                f'Extract to: {data_dir}\n'
                f'Expected structure: {data_dir}/cifar-10-batches-bin/data_batch_1.bin'
            ) from e2

    print('==> Extracting...')
    with tarfile.open(tar_path, 'r:gz') as tar:
        tar.extractall(extract_dir)

    # Find dataset path: some archives create cifar-10-batches-bin/, others put files at root
    for candidate in [
        osp.join(extract_dir, 'cifar-10-batches-bin'),
        osp.join(extract_dir, 'cifar-10-batches-bin', 'cifar-10-batches-bin'),
        extract_dir,
    ]:
        if osp.exists(osp.join(candidate, 'data_batch_1.bin')):
            return candidate
    return osp.join(extract_dir, 'cifar-10-batches-bin')


def create_dataset(dataset_dir, usage='train', batch_size=32, input_size=32, num_samples=None):
    """Create CIFAR-10 dataset. Use input_size=32 for fast training (native CIFAR size)."""
    dataset = ds.Cifar10Dataset(
        dataset_dir=dataset_dir,
        usage=usage,
        shuffle=(usage == 'train'),
        num_parallel_workers=4,
        num_samples=num_samples,
    )

    # CIFAR-10 normalization (faster with 32x32 native size)
    mean = [0.4914 * 255, 0.4822 * 255, 0.4465 * 255]
    std = [0.2470 * 255, 0.2435 * 255, 0.2616 * 255]

    trans = [
        Resize((input_size, input_size)),
        Normalize(mean=mean, std=std),
        HWC2CHW(),
    ]
    dataset = dataset.map(operations=trans, input_columns='image', num_parallel_workers=4)
    # Cast label from UInt32 to Int32 (required by SoftmaxCrossEntropyWithLogits)
    dataset = dataset.map(operations=ds.transforms.TypeCast(ms.int32), input_columns='label', num_parallel_workers=4)
    dataset = dataset.batch(batch_size, drop_remainder=(usage == 'train'))
    return dataset


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default=osp.join(_script_dir, '..', '..', 'data', 'cifar-10'),
        help='CIFAR-10 dataset directory (will download if not exists)',
    )
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size (larger=faster on CPU)')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--input-size', type=int, default=32,
                        help='Input size (32=fast/CIFAR native, 224=full VGG/slow)')
    parser.add_argument('--num-samples', type=int, default=None,
                        help='Limit training samples for quick test (e.g. 5000)')
    parser.add_argument(
        '--out-dir',
        type=str,
        default=osp.join(_script_dir, 'logs', 'vgg_cifar10_mindspore'),
        help='Output directory for checkpoints',
    )
    parser.add_argument('--device-target', type=str, default='CPU', choices=['CPU', 'GPU', 'Ascend'])
    args = parser.parse_args()

    ms.set_context(mode=ms.GRAPH_MODE, device_target=args.device_target)

    # 1. Dataset
    data_dir = osp.abspath(args.data_dir)
    dataset_path = download_cifar10(data_dir)
    train_dataset = create_dataset(
        dataset_path, usage='train', batch_size=args.batch_size,
        input_size=args.input_size, num_samples=args.num_samples)
    val_dataset = create_dataset(
        dataset_path, usage='test', batch_size=args.batch_size,
        input_size=args.input_size)

    # 2. Model (VGG16 with 10 classes for CIFAR-10)
    network = vgg_ms.VGG16Model(num_classes=10, dropout=0.5)

    # 3. Loss and optimizer
    loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    optimizer = nn.Momentum(network.trainable_params(), learning_rate=args.lr, momentum=0.9, weight_decay=5e-4)

    # 4. Metrics
    metrics = {'accuracy': nn.Accuracy()}

    # 5. Model
    model = Model(network, loss_fn=loss_fn, optimizer=optimizer, metrics=metrics)

    # 6. Checkpoint callback (save every 5 epochs to reduce I/O)
    os.makedirs(args.out_dir, exist_ok=True)
    steps_per_epoch = train_dataset.get_dataset_size()
    ckpt_config = CheckpointConfig(
        save_checkpoint_steps=steps_per_epoch * 5,
        keep_checkpoint_max=3,
    )
    ckpt_cb = ModelCheckpoint(prefix='vgg16_cifar10', directory=args.out_dir, config=ckpt_config)

    # 7. Train
    print('==> Training VGG16 on CIFAR-10')
    print(f'    Epochs: {args.epochs}, Batch size: {args.batch_size}, LR: {args.lr}')
    print(f'    Input size: {args.input_size}x{args.input_size} (32=fast, 224=slow)')
    if args.num_samples:
        print(f'    Training samples: {args.num_samples} (limited for quick test)')
    print(f'    Output: {args.out_dir}')
    model.train(
        args.epochs,
        train_dataset,
        callbacks=[LossMonitor(), TimeMonitor(), ckpt_cb],
        dataset_sink_mode=False,
    )

    # 8. Evaluate
    print('==> Evaluating on test set')
    result = model.eval(val_dataset, dataset_sink_mode=False)
    print(f'Test accuracy: {result["accuracy"]:.4f}')

    print(f'\n==> Training complete. Checkpoints saved to {args.out_dir}')


if __name__ == '__main__':
    main()
