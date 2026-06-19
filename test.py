# 测试脚本：加载已训练的 checkpoint，在测试集上评估

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report

import baseline_real_scene as base

from train import (
    Anchor2PerceiverIO,
    make_loader,
    evaluate,
    MODALITY_KEYS,
    MODALITY_DISPLAY_NAMES,
    DEVICE,
    BATCH_SIZE,
)


def main() -> None:
    # 确定 checkpoint 路径
    if len(sys.argv) > 1 and sys.argv[1] == "--skip-extraction":
        skip_extraction = True
    else:
        skip_extraction = False

    output_dir = Path(
        os.getenv(
            "SMART_AR_MODEL_OUTPUT_DIR",
            str(base.CODE_DIR / "outputs" / "improved_real_scene_anchor2_perceiver_io"),
        )
    )

    checkpoint_path = output_dir / "improved_real_scene_anchor2.pt"
    scalers_path = output_dir / "scalers.pkl"
    label_encoder_path = output_dir / "label_encoder.pkl"

    base.set_seed(base.RANDOM_SEED)
    scene_cache = base.RealSceneFeatureCache(base.SCENE_CACHE_DIR)

    print(f"[device] {DEVICE}")
    print(f"[checkpoint] {checkpoint_path}")
    print(f"[scalers] {scalers_path}")
    print(f"[label_encoder] {label_encoder_path}")

    # 特征提取
    if not skip_extraction:
        print("[step] feature extraction")
        subprocess.run(
            [sys.executable, str(base.CODE_DIR / "extract_features.py"),
             "--dataset-dir", str(base.DATASET_DIR),
             "--output-dir", str(base.CODE_DIR / "processed_data"),
             "--fisheye-dir", str(base.FISHEYE_VIDEO_DIR),
             "--hololens-dir", str(base.HOLOLENS_VIDEO_DIR)],
            check=False,
        )
    else:
        print("[info] skip feature extraction")

    # 加载测试数据
    print("[step] load test split")
    test_raw_features, test_raw_labels, test_raw_scene_targets, test_scene_selection = base.load_multimodal_data(
        base.TEST_VIDEO_NAMES,
        scene_cache,
    )
    test_joint_labels_raw = base.build_joint_labels(test_raw_labels, test_raw_scene_targets)
    print(f"  {len(test_joint_labels_raw)} samples -> {base.summarize_joint_labels(test_joint_labels_raw)}")

    # 加载 scalers
    with open(scalers_path, "rb") as f:
        scalers = pickle.load(f)
    test_features_scaled = base.apply_scalers(test_raw_features, scalers)

    # 加载 label_encoder
    with open(label_encoder_path, "rb") as f:
        label_encoder = pickle.load(f)
    y_test_joint = label_encoder.transform(test_joint_labels_raw)
    joint_class_names = label_encoder.classes_.tolist()
    intent_class_names = [base.INTENT_NAMES[i] for i in sorted(base.INTENT_NAMES)]
    scene_class_names = [base.SCENE_ID_TO_NAME[i] for i in range(len(base.SCENE_ID_TO_NAME))]

    # 加载 checkpoint
    try:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    model = Anchor2PerceiverIO(
        num_joint_classes=checkpoint["num_joint_classes"],
        num_intent_classes=len(intent_class_names),
        num_scene_classes=len(scene_class_names),
        joint_class_names=joint_class_names,
        model_dim=checkpoint.get("model_dim", 128),
        num_latents=checkpoint.get("num_latents", 8),
        depth=checkpoint.get("depth", 2),
        num_heads=checkpoint.get("num_heads", 4),
        dropout=checkpoint.get("dropout", 0.15),
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[loaded] epoch={checkpoint.get('best_epoch', '?')} val_acc={checkpoint.get('best_val_acc', 0):.4f}")

    # DataLoader
    test_loader = make_loader(
        test_features_scaled,
        y_test_joint,
        test_raw_labels,
        test_raw_scene_targets,
        BATCH_SIZE,
        shuffle=False,
    )

    # 构建 loss 函数（仅用于 evaluate 计算 loss，不影响精度）
    joint_weights = torch.ones(len(joint_class_names), device=DEVICE)
    intent_weights = torch.ones(len(intent_class_names), device=DEVICE)
    scene_weights = torch.ones(len(scene_class_names), device=DEVICE)
    joint_criterion = nn.CrossEntropyLoss(weight=joint_weights)
    intent_criterion = nn.CrossEntropyLoss(weight=intent_weights)
    scene_criterion = nn.CrossEntropyLoss(weight=scene_weights)

    # 测试
    test_metrics = evaluate(model, test_loader, joint_criterion, intent_criterion, scene_criterion)

    # 分类报告
    report = classification_report(
        test_metrics["joint_true"],
        test_metrics["joint_pred"],
        labels=np.arange(len(joint_class_names)),
        target_names=joint_class_names,
        zero_division=0,
        digits=4,
    )
    joint_true_names = label_encoder.inverse_transform(test_metrics["joint_true"])
    joint_pred_names = label_encoder.inverse_transform(test_metrics["joint_pred"])
    y_test_scene_true = np.array([base.split_joint_label(n)[0] for n in joint_true_names], dtype=object)
    y_test_scene_pred = np.array([base.split_joint_label(n)[0] for n in joint_pred_names], dtype=object)
    y_test_intent_true = np.array([base.split_joint_label(n)[1] for n in joint_true_names], dtype=object)
    y_test_intent_pred = np.array([base.split_joint_label(n)[1] for n in joint_pred_names], dtype=object)

    intent_report = classification_report(
        y_test_intent_true, y_test_intent_pred,
        labels=intent_class_names, target_names=intent_class_names, zero_division=0, digits=4,
    )
    scene_report = classification_report(
        y_test_scene_true, y_test_scene_pred,
        labels=scene_class_names, target_names=scene_class_names, zero_division=0, digits=4,
    )

    print("[test]")
    print(report)
    print("[intent_test]")
    print(intent_report)
    print("[scene_test]")
    print(scene_report)

    # 汇总
    joint_acc = float(np.mean(test_metrics["joint_true"] == test_metrics["joint_pred"]))
    intent_acc = float(np.mean(y_test_intent_true == y_test_intent_pred))
    scene_acc = float(np.mean(y_test_scene_true == y_test_scene_pred))
    print(f"\n[summary] joint={joint_acc*100:.2f}% intent={intent_acc*100:.2f}% scene={scene_acc*100:.2f}%")

    # 保存测试指标
    metrics = {
        "test_joint_acc": joint_acc,
        "test_intent_acc": intent_acc,
        "test_scene_acc": scene_acc,
    }
    with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[saved] test_metrics to {output_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
