"""Models, training and evaluation functions."""

from typing import List, Optional, Tuple
from logging import INFO
import math
import time
import difflib

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from transformers import CLIPModel

from flwr.common.logger import log
from flwr.common import ndarrays_to_parameters

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
)

# ==========================================================
# Feature Extractors
# ==========================================================

def efficientnet_b0() -> nn.Module:
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )
    model.classifier = nn.Identity()
    model = nn.Sequential(model, nn.Flatten())
    model.hidden_dimension = 1280
    return model


def mobilenetv3() -> nn.Module:
    model = models.mobilenet_v3_large(
        weights=models.MobileNet_V3_Large_Weights.DEFAULT
    )
    model.classifier = nn.Identity()
    model = nn.Sequential(model, nn.Flatten())
    model.hidden_dimension = 960
    return model


def resnet18() -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model = nn.Sequential(*(list(model.children())[:-1]), nn.Flatten())
    model.hidden_dimension = 512
    return model


def resnet50() -> nn.Module:
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model = nn.Sequential(*(list(model.children())[:-1]), nn.Flatten())
    model.hidden_dimension = 2048
    return model


def clip_vit(name: str) -> nn.Module:
    class ClipVit(nn.Module):
        def __init__(self, vision_model):
            super().__init__()
            self.vision_model = vision_model
            self.hidden_dimension = vision_model.config.hidden_size

        def forward(self, x):
            return self.vision_model(x)[1]

    vision_model = CLIPModel.from_pretrained(name).vision_model
    return ClipVit(vision_model)


# ==========================================================
# Transform
# ==========================================================

def transform(mean: List, std: List) -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


# ==========================================================
# Feature Extraction
# ==========================================================

def extract_features(
    dataloader: DataLoader,
    feature_extractor: nn.Module,
    device: torch.device,
):

    feature_extractor.to(device)
    feature_extractor.eval()

    features, labels = [], []

    for sample in dataloader:
        imgs = sample["img"].to(device)
        lbls = sample["label"].to(device)

        with torch.no_grad():
            feat = feature_extractor(imgs)

        features.append(feat.cpu().numpy())
        labels.append(lbls.cpu().numpy())

    return (
        np.concatenate(features, axis=0),
        np.concatenate(labels, axis=0),
    )


# ==========================================================
# Evaluation (Single-label)
# ==========================================================

def test(
    classifier_head: nn.Linear,
    dataloader: DataLoader,
    feature_extractor: nn.Module,
    device: torch.device,
) -> Tuple[float, ...]:

    classifier_head.eval()
    feature_extractor.eval()
    classifier_head.to(device)
    feature_extractor.to(device)

    correct, total, loss = 0, 0, 0
    all_labels, all_preds = [], []
    top5_correct = 0

    for sample in dataloader:
        samples = sample["img"].to(device)
        labels = sample["label"].to(device)

        with torch.no_grad():
            features = feature_extractor(samples)
            output = classifier_head(features)

        loss += nn.CrossEntropyLoss()(output, labels).item()

        pred = torch.argmax(output, dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)

        all_labels.append(labels.cpu().numpy())
        all_preds.append(pred.cpu().numpy())

        _, top5_pred = torch.topk(output, 5, dim=1)
        top5_correct += (top5_pred == labels.unsqueeze(1)).sum().item()

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)

    accuracy = correct / total
    precision = precision_score(all_labels, all_preds, average="micro")
    recall = recall_score(all_labels, all_preds, average="micro")
    f1 = f1_score(all_labels, all_preds, average="micro")
    hamming = hamming_loss(all_labels, all_preds)
    subset_acc = accuracy_score(all_labels, all_preds)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    top5_accuracy = top5_correct / total

    return (
        loss,
        accuracy,
        precision,
        recall,
        f1,
        hamming,
        subset_acc,
        balanced_acc,
        top5_accuracy,
    )


# ==========================================================
# Evaluation (Multi-label / Flair)
# ==========================================================

def test_flair(
    classifier_head: nn.Linear,
    dataloader: DataLoader,
    feature_extractor: nn.Module,
    device: torch.device,
):

    classifier_head.eval()
    feature_extractor.eval()
    classifier_head.to(device)
    feature_extractor.to(device)

    all_labels, all_preds = [], []
    loss = 0

    for sample in dataloader:
        imgs = sample["img"].to(device)
        labels = sample["label"].to(device).float()

        with torch.no_grad():
            features = feature_extractor(imgs)
            output = classifier_head(features)

        loss += nn.BCEWithLogitsLoss()(output, labels).item()

        preds = torch.sigmoid(output) > 0.5

        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)

    micro_precision = precision_score(all_labels, all_preds, average="micro")
    micro_recall = recall_score(all_labels, all_preds, average="micro")
    micro_f1 = f1_score(all_labels, all_preds, average="micro")
    micro_ap = average_precision_score(all_labels, all_preds, average="micro")

    macro_precision = precision_score(all_labels, all_preds, average="macro")
    macro_recall = recall_score(all_labels, all_preds, average="macro")
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    macro_ap = average_precision_score(all_labels, all_preds, average="macro")

    hamming = hamming_loss(all_labels, all_preds)
    subset_acc = accuracy_score(all_labels, all_preds)

    return (
        loss,
        micro_precision,
        micro_recall,
        micro_f1,
        micro_ap,
        macro_precision,
        macro_recall,
        macro_f1,
        macro_ap,
        hamming,
        subset_acc,
    )


# ==========================================================
# Training (Single-label)
# ==========================================================

def train(
    classifier_head: nn.Linear,
    dataloader: DataLoader,
    opt: torch.optim.Optimizer,
    num_epochs: int,
    device: torch.device,
    max_images: int,
    feature_extractor: Optional[nn.Module] = None,
    global_params: Optional[List[torch.Tensor]] = None,
    proximal_mu: float = 0.0,
):

    classifier_head.to(device)

    if feature_extractor:
        feature_extractor.eval()
        feature_extractor.to(device)

    if global_params and proximal_mu > 0:
        global_params = [p.to(device) for p in global_params]

    for _ in range(num_epochs):

        images_processed = 0

        dataloader = DataLoader(
            dataloader.dataset,
            batch_size=dataloader.batch_size,
            shuffle=True,
        )

        for batch in dataloader:

            if images_processed >= max_images:
                break

            classifier_head.zero_grad()

            samples = batch["img"].to(device)
            labels = batch["label"].to(device)

            if feature_extractor:
                with torch.no_grad():
                    samples = feature_extractor(samples)

            output = classifier_head(samples)
            loss = nn.CrossEntropyLoss()(output, labels)

            if proximal_mu > 0 and global_params:
                proximal_term = sum(
                    (lp - gp).norm(2) ** 2
                    for lp, gp in zip(classifier_head.parameters(), global_params)
                )
                loss += (proximal_mu / 2) * proximal_term

            loss.backward()
            opt.step()

            images_processed += len(batch["img"])


# ==========================================================
# Training (Multi-label / Flair)
# ==========================================================

def train_flair(
    classifier_head: nn.Linear,
    dataloader: DataLoader,
    opt: torch.optim.Optimizer,
    num_epochs: int,
    device: torch.device,
    max_images: int,
    feature_extractor: Optional[nn.Module] = None,
    global_params: Optional[List[torch.Tensor]] = None,
    proximal_mu: float = 0.0,
):

    classifier_head.to(device)

    if feature_extractor:
        feature_extractor.eval()
        feature_extractor.to(device)

    if global_params and proximal_mu > 0:
        global_params = [p.to(device) for p in global_params]

    for _ in range(num_epochs):

        images_processed = 0

        dataloader = DataLoader(
            dataloader.dataset,
            batch_size=dataloader.batch_size,
            shuffle=True,
        )

        for batch in dataloader:

            if images_processed >= max_images:
                break

            classifier_head.zero_grad()

            samples = batch["img"].to(device)
            labels = batch["label"].to(device).float()

            if feature_extractor:
                with torch.no_grad():
                    samples = feature_extractor(samples)

            output = classifier_head(samples)
            loss = nn.BCEWithLogitsLoss()(output, labels)

            if proximal_mu > 0 and global_params:
                proximal_term = sum(
                    (lp - gp).norm(2) ** 2
                    for lp, gp in zip(classifier_head.parameters(), global_params)
                )
                loss += (proximal_mu / 2) * proximal_term

            loss.backward()
            opt.step()

            images_processed += len(batch["img"])


# ==========================================================
# Oort Utilities
# ==========================================================

def compute_label_entropy(dataloader: DataLoader) -> float:

    label_counts = {}
    total = 0

    for batch in dataloader:
        for label in batch["label"]:
            val = label.item()
            label_counts[val] = label_counts.get(val, 0) + 1
            total += 1

    entropy = 0.0
    for count in label_counts.values():
        p = count / total
        entropy -= p * math.log2(p)

    return entropy


def compute_label_entropy_flair(dataloader: DataLoader) -> float:

    label_counts = {}
    total = 0

    for batch in dataloader:
        labels = batch["label"]

        for row in labels:
            for idx in row.nonzero(as_tuple=True)[0]:
                label_counts[idx.item()] = (
                    label_counts.get(idx.item(), 0) + 1
                )
                total += 1

    entropy = 0.0
    for count in label_counts.values():
        p = count / total
        entropy -= p * math.log2(p)

    return entropy


def train_oort(
    classifier_head: nn.Linear,
    dataloader: DataLoader,
    opt: torch.optim.Optimizer,
    num_epochs: int,
    device: torch.device,
    max_images: int,
    label_entropy: float,
    feature_extractor: Optional[nn.Module] = None,
):

    start_time = time.time()

    train(
        classifier_head,
        dataloader,
        opt,
        num_epochs,
        device,
        max_images,
        feature_extractor,
    )

    training_time = time.time() - start_time

    total_tdp_watts = get_total_tdp()
    cost_joules = total_tdp_watts * training_time
    cost_wh = cost_joules / 3600.0

    return float(label_entropy), cost_wh * 100


def train_oort_flair(
    classifier_head: nn.Linear,
    dataloader: DataLoader,
    opt: torch.optim.Optimizer,
    num_epochs: int,
    device: torch.device,
    max_images: int,
    label_entropy: float,
    feature_extractor: Optional[nn.Module] = None,
    proximal_mu: float = 0.0,
    global_params: Optional[List[torch.Tensor]] = None,
):

    start_time = time.time()

    train_flair(
        classifier_head,
        dataloader,
        opt,
        num_epochs,
        device,
        max_images,
        feature_extractor,
        global_params,
        proximal_mu,
    )

    training_time = time.time() - start_time

    total_tdp_watts = get_total_tdp()
    cost_joules = total_tdp_watts * training_time
    cost_wh = cost_joules / 3600.0

    return float(label_entropy), cost_wh * 100


# ==========================================================
# Initial Parameters
# ==========================================================

def get_initial_parameters_v2(
    model: nn.Module,
    num_classes: int,
    name: str,
):

    if name == "efficientnetb0":
        feature_extractor = efficientnet_b0()
    elif name == "resnet18":
        feature_extractor = resnet18()
    elif name == "resnet50":
        feature_extractor = resnet50()
    elif name == "mobilenetv3":
        feature_extractor = mobilenetv3()
    elif name == "openai/clip-vit-base-patch32":
        feature_extractor = clip_vit(name)
    else:
        raise ValueError(f"Model {name} not supported.")

    classifier_head = nn.Linear(
        feature_extractor.hidden_dimension,
        num_classes,
    )

    parameters = [
        val.cpu().numpy()
        for _, val in classifier_head.state_dict().items()
    ]

    return ndarrays_to_parameters(parameters)