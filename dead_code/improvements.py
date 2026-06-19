"""
Model improvements for noise/missing-modality robustness.
Provides optional enhancements for Anchor2PerceiverIO.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_consistency_loss(logits_clean, logits_noisy, temperature=2.0):
    """
    Self-supervised consistency loss using KL divergence.
    Encourages the model to produce similar predictions under noise.
    """
    p_clean = F.log_softmax(logits_clean / temperature, dim=-1)
    p_noisy = F.softmax(logits_noisy / temperature, dim=-1)
    loss = F.kl_div(p_clean, p_noisy, reduction="batchmean") * (temperature ** 2)
    return loss


class ModalityDropout(nn.Module):
    """
    Learnable modality dropout: randomly drops entire modality tokens
    during training, forcing the model to be robust to missing modalities.
    """
    def __init__(self, drop_prob=0.15):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, tokens, modality_mask=None):
        if not self.training or self.drop_prob <= 0:
            return tokens
        if modality_mask is not None:
            mask = modality_mask
        else:
            mask = torch.rand(tokens.shape[0], 1, 1, device=tokens.device) > self.drop_prob
        return tokens * mask.float()


class NoiseAugmentation:
    """
    Feature-level noise augmentation wrapper.
    Adds controlled noise to features during training.
    """
    def __init__(self, noise_std=0.05):
        self.noise_std = noise_std

    def __call__(self, features_dict):
        if self.noise_std <= 0:
            return features_dict
        augmented = {}
        for key, feat in features_dict.items():
            noise = torch.randn_like(feat) * self.noise_std
            augmented[key] = feat + noise
        return augmented


def add_improved_losses(total_loss, outputs, batch_joint_y, intent_criterion,
                        consistency_weight=0.1, outputs_noisy=None):
    """
    Add consistency loss to the total loss if noisy outputs are provided.
    """
    if outputs_noisy is not None and consistency_weight > 0:
        cons_loss = compute_consistency_loss(
            outputs["joint_logits"], outputs_noisy["joint_logits"]
        )
        total_loss = total_loss + consistency_weight * cons_loss
    return total_loss
