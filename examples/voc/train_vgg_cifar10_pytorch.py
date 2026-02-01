#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train PyTorch VGG16 on CIFAR-10 dataset.
Parameters match train_vgg_cifar10_mindspore.py for fair comparison.
"""

import argparse
import os
import os.path as osp

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

# Parameters aligned with train_vgg_cifar10_mindspore.py
_script_dir = osp.dirname(osp.abspath(__file__))

# CIFAR-10 normalization (same as MindSpore version)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def create_model(num_classes=10, dropout=0.5):
    """Create VGG16 with num_classes output (for CIFAR-10). Same as MindSpore."""
    try:
        model = torchvision.models.vgg16(weights=None)
    except TypeError:
        model = torchvision.models.vgg16(pretrained=False)  # older torchvision
    # Replace classifier last layer for CIFAR-10 (10 classes)
    model.classifier[6] = nn.Linear(4096, num_classes)
    return model


def create_dataloaders(data_dir, batch_size=128, input_size=32, num_workers=4, num_samples=None):
    """Create CIFAR-10 train/val dataloaders. Same transforms as MindSpore version."""
    # Same transforms as MindSpore (no augmentation for parameter consistency)
    transform_train = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    transform_val = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train)
    val_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_val)

    if num_samples is not None:
        indices = torch.randperm(len(train_dataset))[:num_samples].tolist()
        train_dataset = Subset(train_dataset, indices)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available())

    return train_loader, val_loader


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train one epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
    return total_loss / len(train_loader), correct / total


def evaluate(model, val_loader, criterion, device):
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    return total_loss / len(val_loader), correct / total


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default=osp.join(_script_dir, '..', '..', 'data', 'cifar-10'),
        help='CIFAR-10 dataset directory (downloads automatically)',
    )
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--input-size', type=int, default=32,
                        help='Input size (32=fast/CIFAR native, 224=full VGG/slow)')
    parser.add_argument('--num-samples', type=int, default=None,
                        help='Limit training samples for quick test (e.g. 5000)')
    parser.add_argument(
        '--out-dir',
        type=str,
        default=osp.join(_script_dir, 'logs', 'vgg_cifar10_pytorch'),
        help='Output directory for checkpoints',
    )
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu, auto-detect if None)')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader workers')
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(device)

    # 1. Dataset (same params as MindSpore)
    data_dir = osp.abspath(args.data_dir)
    train_loader, val_loader = create_dataloaders(
        data_dir, batch_size=args.batch_size, input_size=args.input_size,
        num_workers=args.num_workers, num_samples=args.num_samples)

    # 2. Model (VGG16, 10 classes, dropout=0.5 - same as MindSpore)
    model = create_model(num_classes=10, dropout=0.5)
    model = model.to(device)

    # 3. Loss and optimizer (same as MindSpore: Momentum 0.9, weight_decay 5e-4)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr,
        momentum=0.9, weight_decay=5e-4)

    # 4. Optional: LR scheduler (MindSpore doesn't use, keep consistent)
    # No scheduler for exact parameter match

    # 5. Train & Evaluate
    os.makedirs(args.out_dir, exist_ok=True)
    best_acc = 0.0

    print('==> Training VGG16 on CIFAR-10 (PyTorch)')
    print(f'    Epochs: {args.epochs}, Batch size: {args.batch_size}, LR: {args.lr}')
    print(f'    Input size: {args.input_size}x{args.input_size}')
    if args.num_samples:
        print(f'    Training samples: {args.num_samples} (limited)')
    print(f'    Device: {device}')
    print(f'    Output: {args.out_dir}')
    print('-' * 60)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(f'Epoch {epoch:3d}/{args.epochs} | '
              f'Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | '
              f'Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}')

        # Save checkpoint every 5 epochs (same as MindSpore)
        if epoch % 5 == 0:
            ckpt_path = osp.join(args.out_dir, f'vgg16_cifar10_epoch{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, ckpt_path)
            print(f'    Saved: {ckpt_path}')

        if val_acc > best_acc:
            best_acc = val_acc
            best_path = osp.join(args.out_dir, 'vgg16_cifar10_best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_acc,
            }, best_path)

    # 6. Final evaluation
    print('-' * 60)
    print('==> Final evaluation on test set')
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    print(f'Test accuracy: {val_acc:.4f}')
    print(f'\n==> Training complete. Checkpoints saved to {args.out_dir}')


if __name__ == '__main__':
    main()
