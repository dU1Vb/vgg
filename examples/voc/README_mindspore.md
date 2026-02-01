# MindSpore VGG16 使用说明

本项目已将 VGG16 模型迁移至 MindSpore 框架，结构与 PyTorch 版本完全一致，便于作为 FCN 的 backbone 使用。

## 文件说明

| 文件 | 说明 |
|------|------|
| `torchfcn/models/vgg_mindspore.py` | MindSpore VGG16 模型定义 |
| `torchfcn/models/__init__mindspore__.py` | MindSpore 模型导出 |
| `torchfcn/utils_mindspore.py` | 评估指标（与 torchfcn.utils 一致） |
| `examples/voc/evaluate_vgg_mindspore.py` | VGG 模型验证脚本 |
| `examples/voc/train_vgg_cifar10_mindspore.py` | 使用 CIFAR-10 训练 VGG16 (MindSpore) |
| `examples/voc/train_vgg_cifar10_pytorch.py` | 使用 CIFAR-10 训练 VGG16 (PyTorch，参数与 MindSpore 版一致) |
| `examples/voc/convert_vgg_pytorch_to_mindspore.py` | 权重转换工具 |

## 安装依赖

```bash
pip install mindspore
```

## 使用方法

### 1. 创建模型（无预训练）

```python
from torchfcn.models import vgg_mindspore

model = vgg_mindspore.VGG16(pretrained=False)
```

### 2. 使用预训练权重

首先将 PyTorch 权重转换为 MindSpore 格式：

```bash
# 需要先下载 PyTorch 格式的 vgg16_from_caffe.pth（可通过 fcn 包下载）
python examples/voc/convert_vgg_pytorch_to_mindspore.py vgg16_from_caffe.pth vgg16_mindspore.ckpt
```

然后加载：

```python
model = vgg_mindspore.VGG16(pretrained=True, pretrained_path='vgg16_mindspore.ckpt')
```

### 3. 使用 CIFAR-10 训练 VGG16

**MindSpore：**
```bash
cd examples/voc
python train_vgg_cifar10_mindspore.py

python train_vgg_cifar10_mindspore.py --epochs 30 --batch-size 64 --lr 0.01
python train_vgg_cifar10_mindspore.py --device-target GPU  # 使用 GPU
```

**PyTorch（参数与 MindSpore 版一致）：**
```bash
python train_vgg_cifar10_pytorch.py

python train_vgg_cifar10_pytorch.py --epochs 30 --batch-size 64 --lr 0.01
python train_vgg_cifar10_pytorch.py --device cuda  # 使用 GPU
```

### 4. 验证模型

```bash
cd examples/voc
python evaluate_vgg_mindspore.py
```

### 5. 评估指标

语义分割评估使用与原始项目相同的指标（`torchfcn.utils_mindspore.label_accuracy_score`）：

- Accuracy（整体准确率）
- Accuracy Class（类平均准确率）
- Mean IU（平均交并比）
- FWAV Accuracy（频率加权准确率）

## 模型结构

与 PyTorch torchvision.models.vgg16 完全一致：

- **features**: Conv2d + ReLU + MaxPool2d 序列
- **avgpool**: AdaptiveAvgPool2d((7, 7))
- **classifier**: Dense(25088, 4096) → ReLU → Dropout → Dense(4096, 4096) → ReLU → Dropout → Dense(4096, 1000)

## 注意事项

- 完整的分割评估需要 MindSpore 版本的 FCN 模型（尚未迁移）
- VGG16 作为 FCN32s/FCN16s/FCN8s 的 backbone，结构已兼容 `copy_params_from_vgg16` 所需的 `features` 和 `classifier` 接口
