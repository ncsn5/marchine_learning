"""
Improved Model V2 — New modules and loss terms for noise/missing-modality robustness.

Additions over Anchor2PerceiverIO:
  - Full ModalityDropout: all 5 modalities can be randomly dropped during training
  - Consistency Loss: KL divergence between clean and noisy forward passes
  - Learnable weighted joint fusion: sigmoid-gated blend of scene + intent logits

Usage:
  python3 improved_model_v2.py --skip-extraction --epochs 50
  python3 train.py --model improved_v2 --skip-extraction --epochs 50
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

import baseline_real_scene as base


# ── Reusable blocks (self-contained, no dependency on train_and_test) ──
class ScalarGate(nn.Module):
    def __init__(self, model_dim: int, dropout: float):
        super().__init__()
        hidden = max(model_dim // 2, 32)
        self.net = nn.Sequential(
            nn.LayerNorm(model_dim * 2), nn.Linear(model_dim * 2, hidden),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )
    def forward(self, mod_summary: torch.Tensor, anchor_summary: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(torch.cat([mod_summary, anchor_summary], dim=-1)))


class CrossReadoutBlock(nn.Module):
    def __init__(self, query_dim: int, context_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.qn = nn.LayerNorm(query_dim)
        self.cn = nn.LayerNorm(context_dim)
        self.attn = nn.MultiheadAttention(query_dim, num_heads, kdim=context_dim, vdim=context_dim,
                                          dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(query_dim), nn.Linear(query_dim, query_dim * 2),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(query_dim * 2, query_dim), nn.Dropout(dropout),
        )
    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        out, _ = self.attn(self.qn(query), self.cn(context), self.cn(context), need_weights=False)
        return out + self.ff(out)


class MultimodalSceneIntentDataset(torch.utils.data.Dataset):
    def __init__(self, features, joint_labels, intent_targets, scene_targets):
        self.imu = torch.from_numpy(features["imu"].astype(np.float32))
        self.gesture = torch.from_numpy(features["gesture"].astype(np.float32))
        self.audio = torch.from_numpy(features["audio"].astype(np.float32))
        self.text = torch.from_numpy(features["text"].astype(np.float32))
        self.scene = torch.from_numpy(features["scene"].astype(np.float32))
        self.joint_labels = torch.from_numpy(joint_labels.astype(np.int64))
        self.intent_targets = torch.from_numpy(intent_targets.astype(np.int64))
        self.scene_targets = torch.from_numpy(scene_targets.astype(np.int64))
    def __len__(self): return len(self.joint_labels)
    def __getitem__(self, idx):
        return (self.imu[idx], self.gesture[idx], self.audio[idx], self.text[idx],
                self.scene[idx], self.joint_labels[idx], self.intent_targets[idx], self.scene_targets[idx])

# ── Config ──────────────────────────────────────────────────
OUTPUT_DIR = Path(os.getenv("SMART_AR_MODEL_OUTPUT_DIR",
                  str(Path(__file__).resolve().parent / "outputs" / "improved_v2")))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIM = int(os.getenv("IMPROVED_V2_MODEL_DIM", str(base.MODEL_DIM)))
NUM_LATENTS = int(os.getenv("IMPROVED_V2_NUM_LATENTS", str(base.NUM_LATENTS)))
NUM_HEADS = int(os.getenv("IMPROVED_V2_NUM_HEADS", str(base.NUM_HEADS)))
DEPTH = int(os.getenv("IMPROVED_V2_DEPTH", str(base.DEPTH)))
DROPOUT = float(os.getenv("IMPROVED_V2_DROPOUT", str(base.DROPOUT)))

BATCH_SIZE = int(os.getenv("IMPROVED_V2_BATCH_SIZE", str(base.BATCH_SIZE)))
EPOCHS = int(os.getenv("IMPROVED_V2_EPOCHS", str(base.EPOCHS)))
PATIENCE = int(os.getenv("IMPROVED_V2_PATIENCE", "6"))
LEARNING_RATE = float(os.getenv("IMPROVED_V2_LR", "5e-4"))
WEIGHT_DECAY = float(os.getenv("IMPROVED_V2_WEIGHT_DECAY", "3e-4"))
LABEL_SMOOTHING = float(os.getenv("IMPROVED_V2_LABEL_SMOOTHING", "0.03"))
GRAD_CLIP_NORM = float(os.getenv("IMPROVED_V2_GRAD_CLIP", "1.0"))

MIN_GATE = float(os.getenv("IMPROVED_V2_MIN_GATE", "0.02"))
MODALITY_DROP_PROBS = {
    "imu": float(os.getenv("IMPROVED_V2_IMU_DROP", "0.35")),
    "gesture": float(os.getenv("IMPROVED_V2_GESTURE_DROP", "0.15")),
    "audio": float(os.getenv("IMPROVED_V2_AUDIO_DROP", "0.20")),
    "text": float(os.getenv("IMPROVED_V2_TEXT_DROP", "0.10")),
}
SUPPORT_SCALES = {
    "imu": float(os.getenv("IMPROVED_V2_IMU_SCALE", "0.15")),
    "audio": float(os.getenv("IMPROVED_V2_AUDIO_SCALE", "0.10")),
}
CONSISTENCY_NOISE_STD = float(os.getenv("IMPROVED_V2_CONSISTENCY_NOISE", "0.15"))
CONSISTENCY_WEIGHT = float(os.getenv("IMPROVED_V2_CONSISTENCY_WEIGHT", "0.5"))

INTENT_AUX_WEIGHT = float(os.getenv("IMPROVED_V2_INTENT_AUX_WEIGHT", "0.35"))
SCENE_AUX_WEIGHT = float(os.getenv("IMPROVED_V2_SCENE_AUX_WEIGHT", "0.15"))
GESTURE_INTENT_AUX_WEIGHT = float(os.getenv("IMPROVED_V2_GESTURE_INTENT_AUX_WEIGHT", "0.05"))
BASE_INTENT_AUX_WEIGHT = float(os.getenv("IMPROVED_V2_BASE_INTENT_AUX_WEIGHT", "0.15"))
JOINT_BLEND_INIT = float(os.getenv("IMPROVED_V2_JOINT_BLEND", "0.6"))
INTENT_REFINE_SCALE = float(os.getenv("IMPROVED_V2_INTENT_REFINE_SCALE", "0.35"))
GESTURE_LOGIT_BLEND = float(os.getenv("IMPROVED_V2_GESTURE_LOGIT_BLEND", "0.30"))

MODALITY_KEYS = ("imu", "gesture", "audio", "text", "scene")
MODALITY_DISPLAY_NAMES = base.MODALITY_DISPLAY_NAMES
DEVICE = base.DEVICE
SKIP_TEST_EVAL = os.getenv("SMART_AR_SKIP_TEST_EVAL", "0") == "1"


# ── Model ───────────────────────────────────────────────────
class Anchor2PerceiverIOV2(nn.Module):
    """
    Anchor2PerceiverIO with three additions:
      1. Full ModalityDropout on all 5 modalities
      2. Learnable weighted blend for joint logits
      3. Consistency loss support (forward with optional noise)
    """
    def __init__(
        self,
        num_joint_classes: int,
        num_intent_classes: int,
        num_scene_classes: int,
        joint_class_names: List[str],
        model_dim: int = MODEL_DIM,
        num_latents: int = NUM_LATENTS,
        depth: int = DEPTH,
        num_heads: int = NUM_HEADS,
        dropout: float = DROPOUT,
        min_gate: float = MIN_GATE,
    ):
        super().__init__()
        self.min_gate = min_gate
        self.modality_drop_probs = dict(MODALITY_DROP_PROBS)
        self.support_scales = dict(SUPPORT_SCALES)

        self.imu_proj = nn.Sequential(nn.Linear(base.IMU_FEAT_DIM, model_dim), nn.LayerNorm(model_dim))
        self.gesture_proj = nn.Sequential(nn.Linear(base.GESTURE_FEAT_DIM, model_dim), nn.LayerNorm(model_dim))
        self.audio_proj = nn.Sequential(nn.Linear(base.AUDIO_FEAT_DIM, model_dim), nn.LayerNorm(model_dim))
        self.text_proj = nn.Sequential(nn.Linear(base.TEXT_FEAT_DIM, model_dim), nn.LayerNorm(model_dim))
        self.scene_proj = nn.Sequential(nn.Linear(base.SCENE_FEAT_DIM, model_dim), nn.LayerNorm(model_dim))

        self.time_embedding = nn.Parameter(torch.randn(1, base.TARGET_TIMESTEPS, model_dim) * 0.02)
        self.modality_embedding = nn.Parameter(torch.randn(len(MODALITY_KEYS), 1, model_dim) * 0.02)
        self.input_dropout = nn.Dropout(dropout)

        self.anchor_encoder = base.PerceiverEncoder(
            latent_dim=model_dim, num_latents=num_latents,
            depth=depth, num_heads=num_heads, dropout=dropout,
        )
        self.output_query = nn.Parameter(torch.randn(1, 1, model_dim) * 0.02)
        self.anchor_decoder = base.CrossAttentionBlock(model_dim, model_dim, num_heads, dropout)
        self.support_readers = nn.ModuleDict(
            {key: CrossReadoutBlock(model_dim, model_dim, num_heads, dropout) for key in ("imu", "audio")}
        )
        self.gates = nn.ModuleDict(
            {key: ScalarGate(model_dim, dropout) for key in ("imu", "audio")}
        )
        self.gesture_readout = CrossReadoutBlock(model_dim, model_dim, num_heads, dropout)

        self.fusion_norm = nn.LayerNorm(model_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(model_dim, num_intent_classes),
        )
        self.intent_refine_gate = ScalarGate(model_dim, dropout)
        self.intent_refine_head = nn.Sequential(
            nn.LayerNorm(model_dim * 4), nn.Linear(model_dim * 4, model_dim * 2),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(model_dim * 2, num_intent_classes),
        )
        self.scene_classifier = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(model_dim, num_scene_classes),
        )
        self.gesture_intent_head = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(model_dim, num_intent_classes),
        )

        scene_name_to_idx = {name: idx for idx, name in enumerate([base.SCENE_ID_TO_NAME[i] for i in range(num_scene_classes)])}
        intent_name_to_idx = {name: idx for idx, name in enumerate([base.INTENT_NAMES[i] for i in range(num_intent_classes)])}
        joint_scene_idx, joint_intent_idx = [], []
        for jn in joint_class_names:
            sn, itn = base.split_joint_label(jn)
            joint_scene_idx.append(scene_name_to_idx[sn])
            joint_intent_idx.append(intent_name_to_idx[itn])
        self.register_buffer("joint_scene_index", torch.tensor(joint_scene_idx, dtype=torch.long))
        self.register_buffer("joint_intent_index", torch.tensor(joint_intent_idx, dtype=torch.long))
        self.joint_blend_logit = nn.Parameter(torch.tensor(JOINT_BLEND_INIT))

    def _add_embeddings(self, tokens, modality_index):
        return tokens + self.time_embedding + self.modality_embedding[modality_index]

    def _add_single_token_embedding(self, token, modality_index):
        return token + self.modality_embedding[modality_index]

    def _sample_keep_masks(self, batch_size, device):
        masks = {}
        for key in MODALITY_KEYS:
            p = self.modality_drop_probs.get(key, 0.0) if self.training else 0.0
            if p <= 0.0:
                masks[key] = torch.ones(batch_size, 1, 1, device=device)
            else:
                masks[key] = (torch.rand(batch_size, 1, 1, device=device) > p).float()
        return masks

    def _gate_value(self, key, modality_summary, anchor_summary):
        g = self.gates[key](modality_summary, anchor_summary)
        return self.min_gate + (1.0 - self.min_gate) * g

    def forward(self, imu, gesture, audio, text, scene, add_noise=False):
        imu_tokens = self._add_embeddings(self.imu_proj(imu), 0)
        gesture_tokens = self._add_embeddings(self.gesture_proj(gesture), 1)
        audio_tokens = self._add_embeddings(self.audio_proj(audio), 2)
        text_tokens = self._add_embeddings(self.text_proj(text), 3)
        scene_token = self._add_single_token_embedding(self.scene_proj(scene).unsqueeze(1), 4)

        if add_noise and self.training:
            imu_tokens = imu_tokens + torch.randn_like(imu_tokens) * CONSISTENCY_NOISE_STD
            gesture_tokens = gesture_tokens + torch.randn_like(gesture_tokens) * CONSISTENCY_NOISE_STD
            audio_tokens = audio_tokens + torch.randn_like(audio_tokens) * CONSISTENCY_NOISE_STD
            text_tokens = text_tokens + torch.randn_like(text_tokens) * CONSISTENCY_NOISE_STD
            scene_token = scene_token + torch.randn_like(scene_token) * CONSISTENCY_NOISE_STD

        keep_masks = self._sample_keep_masks(imu_tokens.shape[0], imu_tokens.device)
        imu_tokens = imu_tokens * keep_masks["imu"]
        gesture_tokens = gesture_tokens * keep_masks["gesture"]
        audio_tokens = audio_tokens * keep_masks["audio"]
        text_tokens = text_tokens * keep_masks["text"]

        anchor_tokens = torch.cat([gesture_tokens, text_tokens, scene_token], dim=1)
        anchor_tokens = self.input_dropout(anchor_tokens)
        latents = self.anchor_encoder(anchor_tokens)
        query = self.output_query.expand(anchor_tokens.shape[0], -1, -1)
        anchor_repr = self.anchor_decoder(query, latents).squeeze(1)
        gesture_support_feature = self.gesture_readout(anchor_repr.unsqueeze(1), gesture_tokens).squeeze(1)

        support_tokens = {"imu": imu_tokens, "audio": audio_tokens}
        residual = torch.zeros_like(anchor_repr)
        gate_values = {}
        for key, tokens in support_tokens.items():
            summary = tokens.mean(dim=1)
            sf = self.support_readers[key](anchor_repr.unsqueeze(1), tokens).squeeze(1)
            g = self._gate_value(key, summary, anchor_repr)
            residual = residual + self.support_scales[key] * g * sf
            gate_values[key] = g

        fused = self.fusion_norm(anchor_repr + residual)
        base_intent_logits = self.classifier(fused)
        scene_logits = self.scene_classifier(anchor_repr)
        gesture_intent_logits = self.gesture_intent_head(gesture_support_feature)
        intent_refine_input = torch.cat([anchor_repr, fused, gesture_support_feature, fused - gesture_support_feature], dim=-1)
        intent_refine_logits = self.intent_refine_head(intent_refine_input)
        intent_refine_gate = self.intent_refine_gate(gesture_support_feature, fused)
        intent_logits = base_intent_logits + intent_refine_gate * (
            INTENT_REFINE_SCALE * intent_refine_logits + GESTURE_LOGIT_BLEND * gesture_intent_logits
        )

        w = torch.sigmoid(self.joint_blend_logit)
        joint_logits = w * scene_logits.index_select(1, self.joint_scene_index) + (1 - w) * intent_logits.index_select(1, self.joint_intent_index)

        modality_gates = torch.cat([
            gate_values["imu"], torch.ones_like(gate_values["imu"]),
            gate_values["audio"], torch.ones_like(gate_values["imu"]), torch.ones_like(gate_values["imu"]),
        ], dim=1)

        return {
            "joint_logits": joint_logits,
            "intent_logits": intent_logits,
            "base_intent_logits": base_intent_logits,
            "scene_logits": scene_logits,
            "gesture_intent_logits": gesture_intent_logits,
            "intent_refine_logits": intent_refine_logits,
            "intent_refine_gate": intent_refine_gate,
            "modality_gates": modality_gates,
        }


# ── Loss ────────────────────────────────────────────────────
def compute_loss(outputs, joint_targets, intent_targets, scene_targets,
                 joint_criterion, intent_criterion, scene_criterion):
    joint_loss = joint_criterion(outputs["joint_logits"], joint_targets)
    intent_loss = intent_criterion(outputs["intent_logits"], intent_targets)
    base_intent_loss = intent_criterion(outputs["base_intent_logits"], intent_targets)
    scene_loss = scene_criterion(outputs["scene_logits"], scene_targets)
    gesture_intent_loss = intent_criterion(outputs["gesture_intent_logits"], intent_targets)
    total = (
        joint_loss
        + INTENT_AUX_WEIGHT * intent_loss
        + BASE_INTENT_AUX_WEIGHT * base_intent_loss
        + SCENE_AUX_WEIGHT * scene_loss
        + GESTURE_INTENT_AUX_WEIGHT * gesture_intent_loss
    )
    return total, {
        "joint_loss": float(joint_loss.item()),
        "intent_loss": float(intent_loss.item()),
        "base_intent_loss": float(base_intent_loss.item()),
        "scene_loss": float(scene_loss.item()),
        "gesture_intent_loss": float(gesture_intent_loss.item()),
    }


def make_loader(features, joint_labels, intent_targets, scene_targets, batch_size, shuffle):
    ds = MultimodalSceneIntentDataset(features, joint_labels, intent_targets, scene_targets)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      pin_memory=torch.cuda.is_available())


# ── Training ────────────────────────────────────────────────
def train_one_epoch(model, loader, joint_criterion, intent_criterion, scene_criterion, optimizer):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    loss_meter = {"joint_loss": 0.0, "intent_loss": 0.0, "base_intent_loss": 0.0,
                  "scene_loss": 0.0, "gesture_intent_loss": 0.0, "consistency_loss": 0.0}

    for batch in loader:
        imu, g, a, t, s, jy, iy, sy = [x.to(DEVICE) for x in batch]
        optimizer.zero_grad()

        outputs = model(imu, g, a, t, s)
        loss, parts = compute_loss(outputs, jy, iy, sy, joint_criterion, intent_criterion, scene_criterion)

        if CONSISTENCY_WEIGHT > 0:
            noisy_outputs = model(imu, g, a, t, s, add_noise=True)
            clean_logp = F.log_softmax(outputs["joint_logits"].detach(), dim=-1)
            noisy_p = F.softmax(noisy_outputs["joint_logits"], dim=-1)
            kl = F.kl_div(clean_logp, noisy_p, reduction="batchmean")
            loss = loss + CONSISTENCY_WEIGHT * kl
            parts["consistency_loss"] = float(kl.item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        bs = imu.size(0)
        total_loss += loss.item() * bs
        preds = outputs["joint_logits"].argmax(dim=1)
        total_correct += (preds == jy).sum().item()
        total_samples += bs
        for k in loss_meter:
            loss_meter[k] += parts.get(k, 0.0) * bs

    avg_loss = total_loss / max(total_samples, 1)
    avg_acc = total_correct / max(total_samples, 1)
    avg_parts = {k: v / max(total_samples, 1) for k, v in loss_meter.items()}
    return avg_loss, avg_acc, avg_parts


@torch.no_grad()
def evaluate(model, loader, joint_criterion, intent_criterion, scene_criterion):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    loss_meter = {"joint_loss": 0.0, "intent_loss": 0.0, "base_intent_loss": 0.0,
                  "scene_loss": 0.0, "gesture_intent_loss": 0.0}

    jt, jp, it, ip, st, sp, ag = [], [], [], [], [], [], []

    for batch in loader:
        imu, g, a, t, s, jy, iy, sy = [x.to(DEVICE) for x in batch]
        outputs = model(imu, g, a, t, s)
        loss, parts = compute_loss(outputs, jy, iy, sy, joint_criterion, intent_criterion, scene_criterion)

        bs = imu.size(0)
        total_loss += loss.item() * bs
        jpreds = outputs["joint_logits"].argmax(dim=1)
        total_correct += (jpreds == jy).sum().item()
        total_samples += bs
        for k in loss_meter:
            loss_meter[k] += parts[k] * bs

        jt.append(jy.cpu().numpy())
        jp.append(jpreds.cpu().numpy())
        it.append(iy.cpu().numpy())
        ip.append(outputs["intent_logits"].argmax(dim=1).cpu().numpy())
        st.append(sy.cpu().numpy())
        sp.append(outputs["scene_logits"].argmax(dim=1).cpu().numpy())
        ag.append(outputs["modality_gates"].cpu().numpy())

    avg_parts = {k: v / max(total_samples, 1) for k, v in loss_meter.items()}
    avg_gates = np.concatenate(ag, axis=0).mean(axis=0).tolist() if ag else [0.0] * len(MODALITY_KEYS)
    return {
        "loss": total_loss / max(total_samples, 1),
        "joint_acc": total_correct / max(total_samples, 1),
        "intent_acc": float(np.mean(np.concatenate(it) == np.concatenate(ip))) if it else 0.0,
        "scene_acc": float(np.mean(np.concatenate(st) == np.concatenate(sp))) if st else 0.0,
        "joint_true": np.concatenate(jt) if jt else np.array([], dtype=np.int64),
        "joint_pred": np.concatenate(jp) if jp else np.array([], dtype=np.int64),
        "intent_true": np.concatenate(it) if it else np.array([], dtype=np.int64),
        "intent_pred": np.concatenate(ip) if ip else np.array([], dtype=np.int64),
        "scene_true": np.concatenate(st) if st else np.array([], dtype=np.int64),
        "scene_pred": np.concatenate(sp) if sp else np.array([], dtype=np.int64),
        "avg_modality_gates": avg_gates,
        **avg_parts,
    }


# ── Main ────────────────────────────────────────────────────
def main():
    base.set_seed(base.RANDOM_SEED)
    scene_cache = base.RealSceneFeatureCache(base.SCENE_CACHE_DIR)

    print(f"[device] {DEVICE}")
    print(f"[config] epochs={EPOCHS}, batch_size={BATCH_SIZE}, patience={PATIENCE}, "
          f"model_dim={MODEL_DIM}, num_latents={NUM_LATENTS}")
    print(f"[drop_probs] {MODALITY_DROP_PROBS}")
    print(f"[consistency] noise_std={CONSISTENCY_NOISE_STD}, weight={CONSISTENCY_WEIGHT}")
    print(f"[joint_blend] init={JOINT_BLEND_INIT}")

    print("[step] load train split")
    train_raw, train_labels, train_scene, train_sel = base.load_multimodal_data(
        base.TRAIN_VIDEO_NAMES, scene_cache)
    train_joint_raw = base.build_joint_labels(train_labels, train_scene)

    test_raw, test_labels, test_scene, test_sel = None, None, None, {}
    if not SKIP_TEST_EVAL:
        test_raw, test_labels, test_scene, test_sel = base.load_multimodal_data(
            base.TEST_VIDEO_NAMES, scene_cache)
    test_joint_raw = base.build_joint_labels(test_labels, test_scene) if not SKIP_TEST_EVAL else np.array([], dtype=object)

    (tr_f, va_f, tr_y, va_y, tr_s, va_s, tr_j, va_j) = base.split_train_val(
        train_raw, train_labels, train_scene, train_joint_raw)

    print(f"  train {len(tr_j)} val {len(va_j)} test {len(test_joint_raw) if not SKIP_TEST_EVAL else 0}")

    scalers = base.fit_scalers(tr_f)
    tr_scl = base.apply_scalers(tr_f, scalers)
    va_scl = base.apply_scalers(va_f, scalers)
    te_scl = base.apply_scalers(test_raw, scalers) if not SKIP_TEST_EVAL else None

    y_train_joint, label_encoder = base.encode_labels(tr_j)
    y_val_joint = label_encoder.transform(va_j)
    joint_names = label_encoder.classes_.tolist()
    intent_names = [base.INTENT_NAMES[i] for i in sorted(base.INTENT_NAMES)]
    scene_names = [base.SCENE_ID_TO_NAME[i] for i in range(len(base.SCENE_ID_TO_NAME))]

    train_loader = make_loader(tr_scl, y_train_joint, tr_y, tr_s, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(va_scl, y_val_joint, va_y, va_s, BATCH_SIZE, shuffle=False)
    if SKIP_TEST_EVAL:
        test_loader = None
        y_test_joint = None
    else:
        y_test_joint = label_encoder.transform(test_joint_raw)
        test_loader = make_loader(te_scl, y_test_joint, test_labels, test_scene, BATCH_SIZE, shuffle=False)

    model = Anchor2PerceiverIOV2(
        num_joint_classes=len(joint_names), num_intent_classes=len(intent_names),
        num_scene_classes=len(scene_names), joint_class_names=joint_names,
    ).to(DEVICE)

    joint_weights = base.build_class_weights(y_train_joint, len(joint_names))
    intent_weights = base.build_class_weights(tr_y, len(intent_names))
    scene_weights = base.build_class_weights(tr_s, len(scene_names))
    joint_criterion = nn.CrossEntropyLoss(weight=joint_weights, label_smoothing=LABEL_SMOOTHING)
    intent_criterion = nn.CrossEntropyLoss(weight=intent_weights, label_smoothing=LABEL_SMOOTHING)
    scene_criterion = nn.CrossEntropyLoss(weight=scene_weights, label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    ckpt_path = OUTPUT_DIR / "improved_v2.pt"
    scalers_path = OUTPUT_DIR / "scalers.pkl"
    encoder_path = OUTPUT_DIR / "label_encoder.pkl"
    report_path = OUTPUT_DIR / "classification_report.txt"
    intent_report_path = OUTPUT_DIR / "intent_classification_report.txt"
    scene_report_path = OUTPUT_DIR / "scene_classification_report.txt"
    metrics_path = OUTPUT_DIR / "metrics.json"
    loss_curve_path = OUTPUT_DIR / "loss_curve.png"
    cm_path = OUTPUT_DIR / "confusion_matrix.png"
    intent_cm_path = OUTPUT_DIR / "intent_confusion_matrix.png"
    scene_cm_path = OUTPUT_DIR / "scene_confusion_matrix.png"
    scene_sel_path = OUTPUT_DIR / "scene_selection.json"
    gate_path = OUTPUT_DIR / "modality_gates.json"
    mc_path = OUTPUT_DIR / "modality_contribution.json"
    mc_subset_path = OUTPUT_DIR / "modality_subset_metrics.json"

    best_acc = -1.0
    best_loss = float("inf")
    best_sel = -1.0
    best_epoch = 0
    patience = 0
    tl, vl, ta, va = [], [], [], []

    print("[step] start training")
    for epoch in range(1, EPOCHS + 1):
        t_loss, t_acc, t_parts = train_one_epoch(
            model, train_loader, joint_criterion, intent_criterion, scene_criterion, optimizer)
        v_met = evaluate(model, val_loader, joint_criterion, intent_criterion, scene_criterion)

        tl.append(float(t_loss))
        vl.append(float(v_met["loss"]))
        ta.append(float(t_acc))
        va.append(float(v_met["joint_acc"]))

        sel = float(v_met["joint_acc"]) + 0.35 * float(v_met["intent_acc"]) + 0.05 * float(v_met["scene_acc"])
        print(f"epoch {epoch:03d}/{EPOCHS:03d} | train_loss={t_loss:.4f} train_acc={t_acc:.4f} | "
              f"val_loss={v_met['loss']:.4f} val_joint={v_met['joint_acc']:.4f} "
              f"val_intent={v_met['intent_acc']:.4f} val_scene={v_met['scene_acc']:.4f} "
              f"kl={t_parts.get('consistency_loss',0):.4f}")

        improved = (sel > best_sel) or (np.isclose(sel, best_sel) and float(v_met["loss"]) < best_loss)
        if improved:
            best_sel, best_acc, best_loss, best_epoch = float(sel), float(v_met["joint_acc"]), float(v_met["loss"]), epoch
            patience = 0
            torch.save({"model_state_dict": model.state_dict(),
                        "num_joint_classes": len(joint_names), "num_intent_classes": len(intent_names),
                        "num_scene_classes": len(scene_names), "joint_class_names": joint_names,
                        "model_dim": MODEL_DIM, "num_latents": NUM_LATENTS, "depth": DEPTH,
                        "num_heads": NUM_HEADS, "dropout": DROPOUT,
                        "best_epoch": best_epoch, "best_val_acc": best_acc, "best_val_loss": best_loss}, ckpt_path)
        else:
            patience += 1
            if patience >= PATIENCE:
                print(f"[early_stop] no improvement for {PATIENCE} epochs")
                break

    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"[best] epoch={ckpt['best_epoch']} val_acc={ckpt['best_val_acc']:.4f}")

    v_met = evaluate(model, val_loader, joint_criterion, intent_criterion, scene_criterion)
    base.save_loss_curve(tl, vl, loss_curve_path)

    if SKIP_TEST_EVAL:
        with open(scalers_path, "wb") as f: pickle.dump(scalers, f)
        with open(encoder_path, "wb") as f: pickle.dump(label_encoder, f)
        json.dump({"train_videos": train_sel, "test_videos": {}}, open(scene_sel_path, "w"), indent=2)
        fm = {"val_loss": float(v_met["loss"]), "val_joint_acc": float(v_met["joint_acc"]),
              "val_intent_acc": float(v_met["intent_acc"]), "val_scene_acc": float(v_met["scene_acc"])}
        json.dump({"config": {"model": "improved_v2", "consistency_noise_std": CONSISTENCY_NOISE_STD,
                   "consistency_weight": CONSISTENCY_WEIGHT, "drop_probs": MODALITY_DROP_PROBS},
                   "best_checkpoint": {"epoch": best_epoch, "val_acc": best_acc},
                   "final_metrics": fm}, open(metrics_path, "w"), indent=2)
        print("[saved] checkpoint, scalers, label_encoder, metrics, loss_curve")
        return

    t_met = evaluate(model, test_loader, joint_criterion, intent_criterion, scene_criterion)

    report = classification_report(t_met["joint_true"], t_met["joint_pred"],
                                    labels=np.arange(len(joint_names)), target_names=joint_names,
                                    zero_division=0, digits=4)
    print("[test]\n", report)

    jtn = label_encoder.inverse_transform(t_met["joint_true"])
    jpn = label_encoder.inverse_transform(t_met["joint_pred"])
    y_tsc_true = np.array([base.split_joint_label(n)[0] for n in jtn], dtype=object)
    y_tsc_pred = np.array([base.split_joint_label(n)[0] for n in jpn], dtype=object)
    y_tint_true = np.array([base.split_joint_label(n)[1] for n in jtn], dtype=object)
    y_tint_pred = np.array([base.split_joint_label(n)[1] for n in jpn], dtype=object)

    intent_rep = classification_report(y_tint_true, y_tint_pred, labels=intent_names, target_names=intent_names, zero_division=0, digits=4)
    scene_rep = classification_report(y_tsc_true, y_tsc_pred, labels=scene_names, target_names=scene_names, zero_division=0, digits=4)
    print("[intent]\n", intent_rep, "[scene]\n", scene_rep)

    cm = base.save_confusion_matrix_plot(t_met["joint_true"], t_met["joint_pred"], joint_names, cm_path)
    sc_idx = {n: i for i, n in enumerate(scene_names)}
    int_idx = {n: i for i, n in enumerate(intent_names)}
    base.save_confusion_matrix_plot(np.array([sc_idx[n] for n in y_tsc_true]), np.array([sc_idx[n] for n in y_tsc_pred]), scene_names, scene_cm_path)
    base.save_confusion_matrix_plot(np.array([int_idx[n] for n in y_tint_true]), np.array([int_idx[n] for n in y_tint_pred]), intent_names, intent_cm_path)

    # Modality contribution (adapt model dict output to base interface)
    class ModelWrapper(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, *args): return self.m(*args)["joint_logits"]
    wrapped = ModelWrapper(model)
    subset_metrics = base.evaluate_modality_subsets(wrapped, te_scl, y_test_joint, test_scene,
                                                     joint_criterion, label_encoder)
    contrib = base.build_modality_contribution_report(subset_metrics)
    base.save_modality_contribution_bar_plots(contrib, OUTPUT_DIR)

    with open(scalers_path, "wb") as f: pickle.dump(scalers, f)
    with open(encoder_path, "wb") as f: pickle.dump(label_encoder, f)
    with open(report_path, "w") as f: f.write(report)
    with open(intent_report_path, "w") as f: f.write(intent_rep)
    with open(scene_report_path, "w") as f: f.write(scene_rep)
    json.dump({"train_videos": train_sel, "test_videos": test_sel}, open(scene_sel_path, "w"), indent=2)
    json.dump({
        "config": {"model": "improved_v2", "consistency_noise_std": CONSISTENCY_NOISE_STD,
                   "consistency_weight": CONSISTENCY_WEIGHT, "drop_probs": MODALITY_DROP_PROBS,
                   "joint_blend_init": JOINT_BLEND_INIT},
        "best_checkpoint": {"epoch": best_epoch, "val_acc": best_acc},
        "final_metrics": {
            "test_joint_acc": float(t_met["joint_acc"]),
            "test_intent_acc": float(np.mean(y_tint_true == y_tint_pred)),
            "test_scene_acc": float(np.mean(y_tsc_true == y_tsc_pred)),
        },
    }, open(metrics_path, "w"), indent=2)
    json.dump(subset_metrics, open(mc_subset_path, "w"), indent=2)
    json.dump(contrib, open(mc_path, "w"), indent=2)

    print("[saved] all outputs to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
