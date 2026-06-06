#!/usr/bin/env python3
"""
Textile Defect CNN Classifier

轻量 ResNet18 二分类器，用于：
1. 独立训练/推理：判断整张图是否有缺陷
2. 配合 verify_pipeline.py：对遮挡后的图像重新分类，通过置信度变化清洗伪框

Requirements: torch, torchvision, opencv-python, numpy, pillow
"""

import os
import argparse
from pathlib import Path
from typing import Tuple, Optional, List, Dict

import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# -----------------------
# 配置
# -----------------------
INPUT_SIZE = 224
NUM_CLASSES = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CANONICAL_CLASS_NAMES = ["normal", "defect"]
DEFECT_IDX = CANONICAL_CLASS_NAMES.index("defect")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# -----------------------
# 模型定义
# -----------------------
def build_model(num_classes: int = NUM_CLASSES,
                pretrained: bool = True,
                freeze_backbone: bool = False) -> nn.Module:
    """
    构建 ResNet18 分类器。

    Args:
        num_classes: 类别数（默认 2：正常/缺陷）
        pretrained: 是否加载 ImageNet 预训练权重
        freeze_backbone: 是否冻结 backbone（仅训练分类头）
    """
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Linear(128, num_classes),
    )

    return model.to(DEVICE)


# -----------------------
# 数据集
# -----------------------
class TextileDataset(Dataset):
    """
    从目录结构加载数据集：
    data_root/
      train/
        normal/    ← 正常布料
        defect/    ← 缺陷布料
      val/
        normal/
        defect/
    """

    def __init__(self, root_dir: str, split: str = "train", augment: bool = False):
        self.root_dir = Path(root_dir) / split
        self.augment = augment
        self.samples: List[Tuple[str, int]] = []

        dir_map = {d.name: d for d in self.root_dir.iterdir() if d.is_dir()}
        self.class_names = list(CANONICAL_CLASS_NAMES)
        missing = [n for n in self.class_names if n not in dir_map]
        if missing:
            found = sorted(dir_map.keys())
            print(f"[WARN] 缺少目录 {missing}，发现: {found}，回退到 sorted 排序")
            self.class_names = found

        if len(self.class_names) != 2:
            print(f"[WARN] 发现 {len(self.class_names)} 个类别: {self.class_names}，期望 2 类 (normal/defect)")

        for label_idx, class_name in enumerate(self.class_names):
            class_dir = dir_map.get(class_name)
            if class_dir is None:
                continue
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.tif"]:
                for img_path in class_dir.glob(ext):
                    self.samples.append((str(img_path), label_idx))

        if not self.samples:
            raise RuntimeError(f"在 {self.root_dir} 下未找到任何图像。"
                               f"请确保目录结构为 {split}/normal/ 和 {split}/defect/")

        print(f"[{split}] 加载 {len(self.samples)} 张图像, 类别: {self.class_names}")

        self.base_transform = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ])

        self.aug_transform = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"[WARN] 无法读取 {img_path}: {e}，跳过")
            return self.__getitem__((idx + 1) % len(self.samples))

        if self.augment:
            img = self.aug_transform(img)
        else:
            img = self.base_transform(img)

        return img, label


# -----------------------
# 训练
# -----------------------
def train_one_epoch(model, dataloader, criterion, optimizer, epoch, total_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(dataloader):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if batch_idx % 20 == 0:
            print(f"  Epoch {epoch}/{total_epochs} | Batch {batch_idx}/{len(dataloader)} "
                  f"| Loss: {loss.item():.4f} | Acc: {100.*correct/total:.1f}%")

    return running_loss / len(dataloader), 100. * correct / total


@torch.no_grad()
def validate(model, dataloader, criterion, defect_idx: int = DEFECT_IDX):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_probs: List[float] = []
    all_labels: List[int] = []

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        running_loss += loss.item()
        probs = torch.softmax(outputs, dim=1)[:, defect_idx]
        all_probs.extend(probs.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    val_acc = 100. * correct / total if total > 0 else 0.0

    auroc = _compute_auroc(all_probs, all_labels, defect_idx)

    return running_loss / max(len(dataloader), 1), val_acc, all_probs, all_labels, auroc


def _compute_auroc(probs: List[float], labels: List[int], defect_idx: int) -> float:
    """
    手动计算 Image AUROC（不依赖 sklearn）。
    probs: 每张图的缺陷类概率
    labels: 真实标签 (defect_idx 为正类)
    """
    if not probs or not labels:
        return 0.0

    pairs = sorted(zip(probs, labels), key=lambda x: x[0], reverse=True)
    total_pos = sum(1 for _, l in pairs if l == defect_idx)
    total_neg = len(pairs) - total_pos

    if total_pos == 0 or total_neg == 0:
        return 0.0

    tp = 0
    fp = 0
    tpr_prev = 0.0
    fpr_prev = 0.0
    auroc = 0.0

    i = 0
    while i < len(pairs):
        prob_thresh = pairs[i][0]
        while i < len(pairs) and pairs[i][0] == prob_thresh:
            if pairs[i][1] == defect_idx:
                tp += 1
            else:
                fp += 1
            i += 1

        tpr = tp / total_pos
        fpr = fp / total_neg
        auroc += (fpr - fpr_prev) * (tpr + tpr_prev) / 2
        tpr_prev = tpr
        fpr_prev = fpr

    # Extend the ROC curve to (1, 1)
    if fpr_prev < 1.0:
        auroc += (1.0 - fpr_prev) * (1.0 + tpr_prev) / 2

    return auroc


def _flatten_hook_output(layer: str, output: torch.Tensor) -> torch.Tensor:
    if layer == "layer4" and output.ndim == 4:
        output = F.adaptive_avg_pool2d(output, 1)
    return output.flatten(1).detach().cpu()


class EmbeddingBackboneExtractor:
    """Optional pretrained backbone used only for embedding drift extraction.

    The binary defect classifier remains unchanged; this extractor only replaces
    the feature space used by `extract_feature()` in verification pipelines.
    """

    def __init__(self, backbone_name: str, device: torch.device):
        self.device = device
        self.backbone_name = backbone_name
        self.transform = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ])
        self.model = self._build_backbone(backbone_name)
        self.model.to(self.device)
        self.model.eval()
        self.supported_layers = ["avgpool"]

    def _build_backbone(self, backbone_name: str) -> nn.Module:
        if backbone_name == "resnet18":
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.feature_dim = 512
            self.supported_layers = ["layer1", "layer2", "layer3", "layer4", "avgpool"]
            return model

        if backbone_name in {"vit_b16", "dinov2_vits14"}:
            try:
                import timm
            except ImportError as exc:
                raise ImportError(
                    f"embedding_backbone={backbone_name} 需要安装 timm，请先 `pip install timm`"
                ) from exc

            if backbone_name == "vit_b16":
                self.feature_dim = 768
                return timm.create_model("vit_base_patch16_224", pretrained=True)

            self.feature_dim = 384
            return timm.create_model("vit_small_patch14_dinov2", pretrained=True, img_size=224)

        raise ValueError(
            f"未知 embedding_backbone: {backbone_name}, 可选: resnet18, vit_b16, dinov2_vits14"
        )

    def _preprocess(self, rgb_srgb: np.ndarray) -> torch.Tensor:
        rgb_u8 = (np.clip(rgb_srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        pil_img = Image.fromarray(rgb_u8, mode="RGB")
        tensor = self.transform(pil_img).unsqueeze(0)
        return tensor.to(self.device)

    @torch.no_grad()
    def extract_feature(self, rgb_srgb: np.ndarray, layer: str = "avgpool") -> np.ndarray:
        tensor = self._preprocess(rgb_srgb)

        if self.backbone_name == "resnet18":
            layer_map = {
                "layer1": self.model.layer1,
                "layer2": self.model.layer2,
                "layer3": self.model.layer3,
                "layer4": self.model.layer4,
                "avgpool": self.model.avgpool,
            }
            if layer not in layer_map:
                raise ValueError(f"未知 layer: {layer}, 可选: {list(layer_map.keys())}")

            feat_holder = [None]

            def hook_fn(module, input, output):
                feat_holder[0] = _flatten_hook_output(layer, output)

            handle = layer_map[layer].register_forward_hook(hook_fn)
            try:
                _ = self.model(tensor)
            finally:
                handle.remove()

            if feat_holder[0] is None:
                raise RuntimeError(f"{layer} hook 未捕获到特征，请检查模型结构")
            return feat_holder[0][0].numpy().astype(np.float32)

        if layer != "avgpool":
            raise ValueError(f"{self.backbone_name} 仅支持 layer='avgpool'，收到: {layer}")

        features = self.model.forward_features(tensor)
        if isinstance(features, dict):
            if "x_norm_clstoken" in features:
                cls_token = features["x_norm_clstoken"]
            elif "x_cls_token" in features:
                cls_token = features["x_cls_token"]
            elif "x_norm_patchtokens" in features:
                cls_token = features["x_norm_patchtokens"].mean(dim=1)
            else:
                raise RuntimeError(f"{self.backbone_name} forward_features 返回了未知字典键: {list(features.keys())}")
        else:
            if features.ndim == 3:
                cls_token = features[:, 0, :]
            elif features.ndim == 2:
                cls_token = features
            else:
                raise RuntimeError(f"{self.backbone_name} forward_features 返回了未知形状: {tuple(features.shape)}")
        return cls_token[0].detach().cpu().numpy().astype(np.float32)


def train_model(data_root: str,
                output_path: str = "checkpoint.pth",
                epochs: int = 30,
                batch_size: int = 32,
                lr: float = 1e-3,
                freeze_backbone_epochs: int = 5,
                pretrained: bool = True):
    """
    完整训练流程：
    1. 冻结 backbone 训练分类头 (freeze_backbone_epochs 轮)
    2. 解冻全模型微调 (剩余轮数)
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    train_dataset = TextileDataset(data_root, split="train", augment=True)
    val_dataset = TextileDataset(data_root, split="val", augment=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=min(4, os.cpu_count() or 1), pin_memory=True,
                              drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=min(2, os.cpu_count() or 1), pin_memory=True)

    model = build_model(num_classes=len(train_dataset.class_names),
                        pretrained=pretrained,
                        freeze_backbone=True)

    class_weights = None
    label_counts = {}
    for _, lbl in train_dataset.samples:
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
    if len(label_counts) == 2:
        total = sum(label_counts.values())
        w0 = total / (2 * label_counts.get(0, 1))
        w1 = total / (2 * label_counts.get(1, 1))
        class_weights = torch.tensor([w0, w1], dtype=torch.float32).to(DEVICE)
        print(f"类别权重: {train_dataset.class_names[0]}={w0:.3f}, "
              f"{train_dataset.class_names[1]}={w1:.3f}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_val_auroc = 0.0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        if epoch == freeze_backbone_epochs + 1:
            print(f"\n>>> Epoch {epoch}: 解冻 backbone，全模型微调 <<<")
            for param in model.parameters():
                param.requires_grad = True
            for pg in optimizer.param_groups:
                pg["lr"] = lr * 0.1

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion,
                                                optimizer, epoch, epochs)
        val_loss, val_acc, _, _, val_auroc = validate(model, val_loader, criterion,
                                                       defect_idx=DEFECT_IDX)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch}/{epochs} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.1f}%, AUROC: {val_auroc:.4f} | "
              f"LR: {current_lr:.2e}")

        if val_auroc > best_val_auroc:
            best_val_acc = val_acc
            best_val_auroc = val_auroc
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_auroc": val_auroc,
                "class_names": train_dataset.class_names,
            }, output_path)
            print(f"  >>> 保存最佳模型 (Val Acc: {val_acc:.1f}%, AUROC: {val_auroc:.4f})")

    print(f"\n训练完成。最佳 Val Acc: {best_val_acc:.1f}%, AUROC: {best_val_auroc:.4f} @ Epoch {best_epoch}")
    print(f"模型保存至: {output_path}")


# -----------------------
# 推理接口
# -----------------------
class ClassifierInference:
    """
    分类器推理封装，供 verify_pipeline.py 调用。

    Usage:
        # 从 checkpoint 加载
        clf = ClassifierInference("checkpoint.pth")

        # 或直接加载预训练 ResNet18（无需训练）
        clf = ClassifierInference.from_pretrained()

        prob, pred = clf.predict_from_array(rgb_srgb)
    """

    def __init__(self,
                 checkpoint_path: str,
                 device: Optional[str] = None,
                 embedding_backbone: str = "resnet18"):
        self.device = torch.device(device or DEVICE)
        self.embedding_backbone_name = embedding_backbone
        self._load(checkpoint_path)
        self._init_embedding_extractor()

    @classmethod
    def from_pretrained(cls,
                        num_classes: int = 2,
                        device: Optional[str] = None,
                        embedding_backbone: str = "resnet18"):
        """
        直接用 ImageNet 预训练 ResNet18 创建推理实例，无需 checkpoint。

        Args:
            num_classes: 分类头类别数 (默认 2: normal/defect)
            device: 设备

        Returns:
            ClassifierInference 实例
        """
        inst = cls.__new__(cls)
        inst.device = torch.device(device or DEVICE)
        inst.embedding_backbone_name = embedding_backbone
        inst.model = build_model(num_classes=num_classes, pretrained=True, freeze_backbone=False)
        inst.model.to(inst.device)
        inst.model.eval()
        inst.class_names = CANONICAL_CLASS_NAMES if num_classes == 2 else [f"class_{i}" for i in range(num_classes)]
        print(f"[ClassifierInference] 预训练 ResNet18 已加载, 类别数: {num_classes}, 类别: {inst.class_names}")

        inst.transform = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ])
        inst._init_embedding_extractor()
        return inst

    def _init_embedding_extractor(self):
        if self.embedding_backbone_name == "resnet18":
            self.embedding_extractor = None
        else:
            self.embedding_extractor = EmbeddingBackboneExtractor(
                self.embedding_backbone_name,
                self.device,
            )
            print(f"[ClassifierInference] embedding backbone: {self.embedding_backbone_name}")

    def _load(self, checkpoint_path: str):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"模型文件不存在: {checkpoint_path}")

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.class_names = ckpt.get("class_names", ["normal", "defect"])
        num_classes = len(self.class_names)

        self.model = build_model(num_classes=num_classes, pretrained=False, freeze_backbone=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        val_acc = ckpt.get("val_acc", "N/A")
        print(f"[ClassifierInference] 模型已加载, Val Acc: {val_acc}, 类别: {self.class_names}")

        self.transform = transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN.tolist(), std=IMAGENET_STD.tolist()),
        ])

    def _preprocess(self, rgb_srgb: np.ndarray) -> torch.Tensor:
        """
        rgb_srgb: HxWx3, float32, [0,1]
        返回: 1x3x224x224 tensor
        """
        rgb_u8 = (np.clip(rgb_srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        pil_img = Image.fromarray(rgb_u8, mode="RGB")
        tensor = self.transform(pil_img).unsqueeze(0)
        return tensor.to(self.device)

    @torch.no_grad()
    def predict_from_array(self, rgb_srgb: np.ndarray) -> Tuple[float, int, np.ndarray]:
        """
        对一张 sRGB 图像做推理。

        Args:
            rgb_srgb: HxWx3, float32, [0,1]

        Returns:
            prob: 缺陷类的 softmax 概率 (float)
            pred: 预测类别 (int, 0=normal, 1=defect)
            logits: raw logits (shape [num_classes])
        """
        tensor = self._preprocess(rgb_srgb)
        output = self.model(tensor)
        probs = torch.softmax(output, dim=1)
        pred = output.argmax(dim=1).item()

        defect_idx = self.class_names.index("defect") if "defect" in self.class_names else 1
        prob_defect = float(probs[0, defect_idx].cpu())

        return prob_defect, pred, output[0].cpu().numpy()

    @torch.no_grad()
    def extract_feature(self, rgb_srgb: np.ndarray, layer: str = "avgpool") -> np.ndarray:
        """
        提取 backbone embedding：支持多层 (layer1 ~ layer4, avgpool)。

        Args:
            rgb_srgb: HxWx3, float32, [0,1]
            layer:    "layer1" | "layer2" | "layer3" | "layer4" | "avgpool"

        Returns:
            embedding: flatten 后的 numpy 数组 (float32)
        """
        if self.embedding_extractor is not None:
            return self.embedding_extractor.extract_feature(rgb_srgb, layer=layer)

        tensor = self._preprocess(rgb_srgb)

        layer_map = {
            "layer1": self.model.layer1,
            "layer2": self.model.layer2,
            "layer3": self.model.layer3,
            "layer4": self.model.layer4,
            "avgpool": self.model.avgpool,
        }
        if layer not in layer_map:
            raise ValueError(f"未知 layer: {layer}, 可选: {list(layer_map.keys())}")

        feat_holder = [None]

        def hook_fn(module, input, output):
            feat_holder[0] = _flatten_hook_output(layer, output)

        handle = layer_map[layer].register_forward_hook(hook_fn)
        try:
            _ = self.model(tensor)
        finally:
            handle.remove()

        if feat_holder[0] is None:
            raise RuntimeError(f"{layer} hook 未捕获到特征，请检查模型结构")

        return feat_holder[0][0].numpy().astype(np.float32)

    @torch.no_grad()
    def extract_features_multi(self, rgb_srgb: np.ndarray,
                               layers: List[str]) -> Dict[str, np.ndarray]:
        """
        一次前向传播，同时提取多层 embedding。

        Args:
            rgb_srgb: HxWx3, float32, [0,1]
            layers:   要提取的层名列表，如 ["layer1", "layer4", "avgpool"]

        Returns:
            Dict[layer_name, embedding]
        """
        if self.embedding_extractor is not None:
            unsupported = [layer for layer in layers if layer != "avgpool"]
            if unsupported:
                raise ValueError(
                    f"embedding_backbone={self.embedding_backbone_name} 仅支持多层请求中的 'avgpool'，"
                    f"收到: {unsupported}"
                )
            return {"avgpool": self.embedding_extractor.extract_feature(rgb_srgb, layer="avgpool")}

        tensor = self._preprocess(rgb_srgb)

        layer_map = {
            "layer1": self.model.layer1,
            "layer2": self.model.layer2,
            "layer3": self.model.layer3,
            "layer4": self.model.layer4,
            "avgpool": self.model.avgpool,
        }

        feat_holders: Dict[str, List] = {}
        handles = []

        for layer in layers:
            if layer not in layer_map:
                raise ValueError(f"未知 layer: {layer}")
            holder = [None]
            feat_holders[layer] = holder

            def make_hook(h, layer_name):
                def hook_fn(module, input, output):
                    h[0] = _flatten_hook_output(layer_name, output)
                return hook_fn

            handle = layer_map[layer].register_forward_hook(make_hook(holder, layer))
            handles.append(handle)

        try:
            _ = self.model(tensor)
        finally:
            for h in handles:
                h.remove()

        result = {}
        for layer in layers:
            if feat_holders[layer][0] is None:
                raise RuntimeError(f"{layer} hook 未捕获到特征")
            result[layer] = feat_holders[layer][0][0].numpy().astype(np.float32)
        return result

    @torch.no_grad()
    def extract_spatial_features(self, rgb_srgb: np.ndarray,
                                 layers: List[str]) -> Dict[str, np.ndarray]:
        tensor = self._preprocess(rgb_srgb)

        layer_map = {
            "layer1": self.model.layer1,
            "layer2": self.model.layer2,
            "layer3": self.model.layer3,
            "layer4": self.model.layer4,
        }

        feat_holders: Dict[str, List] = {}
        handles = []

        for layer in layers:
            if layer not in layer_map:
                raise ValueError(f"Spatial extraction not supported for {layer}, use layer1-4")
            holder = [None]
            feat_holders[layer] = holder

            def make_hook(h):
                def hook_fn(module, input, output):
                    h[0] = output.detach().cpu()
                return hook_fn

            handle = layer_map[layer].register_forward_hook(make_hook(holder))
            handles.append(handle)

        try:
            _ = self.model(tensor)
        finally:
            for h in handles:
                h.remove()

        result = {}
        for layer in layers:
            if feat_holders[layer][0] is None:
                raise RuntimeError(f"{layer} hook failed")
            feat = feat_holders[layer][0][0].numpy().astype(np.float32)
            result[layer] = feat
        return result


# -----------------------
# CLI
# -----------------------
def main():
    parser = argparse.ArgumentParser(description="纺织品缺陷 CNN 分类器")
    sub = parser.add_subparsers(dest="command")

    # train
    p_train = sub.add_parser("train", help="训练模型")
    p_train.add_argument("--data-root", required=True, help="数据集根目录 (含 train/val)")
    p_train.add_argument("--output", default="checkpoint.pth", help="模型保存路径")
    p_train.add_argument("--epochs", type=int, default=30)
    p_train.add_argument("--batch-size", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--freeze-epochs", type=int, default=5,
                          help="冻结 backbone 训练分类头的轮数")
    p_train.add_argument("--no-pretrained", action="store_true", help="不使用预训练权重")

    # predict
    p_pred = sub.add_parser("predict", help="单张推理")
    p_pred.add_argument("--checkpoint", required=True, help="模型权重路径")
    p_pred.add_argument("--image", required=True, help="待预测图像")

    args = parser.parse_args()

    if args.command == "train":
        train_model(
            data_root=args.data_root,
            output_path=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            freeze_backbone_epochs=args.freeze_epochs,
            pretrained=not args.no_pretrained,
        )

    elif args.command == "predict":
        clf = ClassifierInference(args.checkpoint)
        img = cv2.imread(args.image)
        if img is None:
            print(f"无法读取图像: {args.image}")
            return
        rgb = img[:, :, ::-1].astype(np.float32) / 255.0
        prob, pred, _ = clf.predict_from_array(rgb)
        label = clf.class_names[pred]
        print(f"图像: {args.image}")
        print(f"预测: {label} (class {pred}), 缺陷概率: {prob:.4f}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
