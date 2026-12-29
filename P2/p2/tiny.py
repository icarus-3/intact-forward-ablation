"""Construct the same tiny ViT directly via Transformers. Verify complete P1 init fingerprint."""

import torch
from transformers import ViTModel, ViTConfig
from hydra.utils import instantiate


def vit_hf(size, patch_size, image_size, pretrained, use_mask_token):
    assert (size, patch_size, image_size, pretrained, use_mask_token) == ("tiny", 14, 112, False, False)
    c = ViTConfig(
        hidden_size=192,
        num_hidden_layers=12,
        num_attention_heads=3,
        intermediate_size=768,
        image_size=image_size,
        patch_size=patch_size,
    )
    m = ViTModel(c, add_pooling_layer=False, use_mask_token=False)
    m.config.interpolate_pos_encoding = True
    return m


def build(seed):
    from rt_joint import config

    cfg = config()
    assert cfg.encoder._target_ == "stable_pretraining.backbone.utils.vit_hf"
    cfg.encoder._target_ = "tiny.vit_hf"
    torch.manual_seed(seed)
    return instantiate(cfg)
