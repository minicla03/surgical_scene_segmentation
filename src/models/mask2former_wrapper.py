from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from transformers import (
    Mask2FormerConfig,
    Mask2FormerForUniversalSegmentation,
    ResNetBackbone,
    ResNetConfig,
    SwinConfig,
    SwinModel,
)

from src.engine.losses import IGNORE_LABEL
from src.models.pretrained_normalization import PRETRAINED_SOURCES

# Swin hyper-parameters that must agree between the ImageNet backbone and the Mask2Former
# architecture, otherwise the weights do not describe the same network.
_SWIN_ARCH_KEYS = (
    "embed_dim",
    "depths",
    "num_heads",
    "window_size",
    "patch_size",
    "num_channels",
    "mlp_ratio",
    "qkv_bias",
    "use_absolute_embeddings",
)

# Same, for a ResNet backbone.
_RESNET_ARCH_KEYS = (
    "depths",
    "hidden_sizes",
    "embedding_size",
    "layer_type",
    "hidden_act",
    "num_channels",
    "downsample_in_first_stage",
    "downsample_in_bottleneck",
)


class Mask2FormerWrapper(torch.nn.Module):

    def __init__(
        self,
        checkpoint: Optional[str],
        num_labels: int,
        pretrained: bool = False,
        pretrained_source: str = "ade20k",
        backbone_checkpoint: Optional[str] = None,
        num_queries: Optional[int] = None,
        freeze_backbone_stages: int = 0,
    ):
        """
        Args:
            checkpoint: Mask2Former checkpoint. It always defines the architecture; with
                ``pretrained_source="ade20k"`` its weights are loaded as well.
            pretrained: False = random initialisation (from scratch).
            pretrained_source: with ``pretrained=True``:
                ``"ade20k"``   -> whole model from ``checkpoint`` (backbone + pixel decoder +
                                  transformer decoder); only the class head is re-initialised;
                ``"imagenet"`` -> same architecture as ``checkpoint``, randomly initialised, with
                                  only the backbone (Swin or ResNet) loaded from ``backbone_checkpoint``.
            backbone_checkpoint: ImageNet backbone checkpoint (required for ``"imagenet"``). Its
                hyper-parameters must match the backbone of ``checkpoint``.
            num_queries: number of object queries. None keeps the checkpoint/default value (100).
                Fewer queries keep the first ``num_queries`` rows of the (pretrained) query
                embeddings, so nothing is re-initialised.
            freeze_backbone_stages: Swin stages frozen, counted from the input (patch embedding
                included). 0 = full fine-tuning (default), 4 = whole backbone frozen.
                Requires pretrained weights: freezing a random backbone is meaningless.
        """
        super().__init__()
        self.is_mask2former = True
        self.num_labels = num_labels
        self.checkpoint = checkpoint
        self.pretrained = pretrained
        self.pretrained_source = str(pretrained_source).lower()
        self.backbone_checkpoint = backbone_checkpoint
        self.freeze_backbone_stages = int(freeze_backbone_stages or 0)

        if not 0 <= self.freeze_backbone_stages <= 4:
            raise ValueError("freeze_backbone_stages must be in [0, 4]")
        if self.freeze_backbone_stages > 0 and not (pretrained and checkpoint is not None):
            raise ValueError(
                "freeze_backbone_stages > 0 requires pretrained weights "
                "(model.pretrained.enabled=true)."
            )
        if pretrained:
            if self.pretrained_source not in PRETRAINED_SOURCES:
                raise ValueError(
                    f"pretrained_source must be one of {PRETRAINED_SOURCES}, got '{pretrained_source}'."
                )
            if checkpoint is None:
                raise ValueError("pretrained=True requires a Mask2Former checkpoint (architecture).")
            if self.pretrained_source == "imagenet" and not backbone_checkpoint:
                raise ValueError(
                    "pretrained_source='imagenet' requires backbone_checkpoint "
                    "(model.pretrained.backbone_checkpoint)."
                )

        if pretrained and self.pretrained_source == "ade20k":
            self.model = Mask2FormerForUniversalSegmentation.from_pretrained(
                checkpoint,
                num_labels=num_labels,
                ignore_mismatched_sizes=True,
            )
        elif checkpoint is not None:
            config = Mask2FormerConfig.from_pretrained(
                checkpoint,
                num_labels=num_labels,
            )
            self.model = Mask2FormerForUniversalSegmentation(config)
            if pretrained and self.pretrained_source == "imagenet":
                self._load_imagenet_backbone(backbone_checkpoint)
        else:
            config = Mask2FormerConfig(num_labels=num_labels)
            self.model = Mask2FormerForUniversalSegmentation(config)

        if num_queries is not None:
            self._set_num_queries(int(num_queries))
        self._freeze_backbone(self.freeze_backbone_stages)

    def _load_imagenet_backbone(self, backbone_checkpoint: str) -> None:
        """Copy the ImageNet Swin weights into the (randomly initialised) Mask2Former backbone.

        Only the backbone is pretrained: the pixel decoder, the transformer decoder and the
        per-stage output norms (``hidden_states_norms``, absent from a classification model)
        keep their random initialisation. Any other missing/unexpected key is an error.
        """
        target_cfg = self.model.config.backbone_config
        if target_cfg.model_type == "resnet":
            self._load_imagenet_resnet(backbone_checkpoint)
            return
        source_cfg = SwinConfig.from_pretrained(backbone_checkpoint)
        mismatched = [
            f"{key}: backbone={getattr(source_cfg, key, None)} vs mask2former={getattr(target_cfg, key, None)}"
            for key in _SWIN_ARCH_KEYS
            if getattr(source_cfg, key, None) != getattr(target_cfg, key, None)
        ]
        if mismatched:
            raise ValueError(
                f"{backbone_checkpoint} is not the same Swin as the Mask2Former backbone: "
                + "; ".join(mismatched)
            )

        source = SwinModel.from_pretrained(backbone_checkpoint, add_pooling_layer=False)
        # layernorm.* is the classification-head norm of SwinModel: Mask2Former does not use it.
        state = {k: v for k, v in source.state_dict().items() if not k.startswith("layernorm.")}
        encoder = self.model.model.pixel_level_module.encoder
        result = encoder.load_state_dict(state, strict=False)

        bad_missing = [k for k in result.missing_keys if not k.startswith("hidden_states_norms.")]
        if bad_missing or result.unexpected_keys:
            raise RuntimeError(
                f"ImageNet backbone {backbone_checkpoint} does not fit the Mask2Former encoder: "
                f"missing={bad_missing[:10]} unexpected={list(result.unexpected_keys)[:10]}"
            )
        print(
            f"[Mask2Former] ImageNet backbone loaded from {backbone_checkpoint}: "
            f"{len(state)} tensors; random init: pixel decoder, transformer decoder, "
            f"{len(result.missing_keys)} hidden_states_norms tensors.",
            flush=True,
        )

    def _load_imagenet_resnet(self, backbone_checkpoint: str) -> None:
        """ResNet version of ``_load_imagenet_backbone``: every weight and BatchNorm buffer."""
        target_cfg = self.model.config.backbone_config
        source_cfg = ResNetConfig.from_pretrained(backbone_checkpoint)
        mismatched = [
            f"{key}: backbone={getattr(source_cfg, key, None)} vs mask2former={getattr(target_cfg, key, None)}"
            for key in _RESNET_ARCH_KEYS
            if getattr(source_cfg, key, None) != getattr(target_cfg, key, None)
        ]
        if mismatched:
            raise ValueError(
                f"{backbone_checkpoint} is not the same ResNet as the Mask2Former backbone: "
                + "; ".join(mismatched)
            )

        source, info = ResNetBackbone.from_pretrained(backbone_checkpoint, output_loading_info=True)
        if info["missing_keys"]:
            raise RuntimeError(f"{backbone_checkpoint}: missing weights {info['missing_keys'][:10]}")
        state = source.state_dict()
        self.model.model.pixel_level_module.encoder.load_state_dict(state, strict=True)
        print(
            f"[Mask2Former] ImageNet backbone loaded from {backbone_checkpoint}: "
            f"{len(state)} tensors; random init: pixel decoder, transformer decoder.",
            flush=True,
        )

    def _set_num_queries(self, num_queries: int) -> None:
        transformer = self.model.model.transformer_module
        current = transformer.queries_features.num_embeddings
        if num_queries == current:
            return
        if not 0 < num_queries < current:
            raise ValueError(
                f"num_queries must be in [1, {current}] (the model has {current}), got {num_queries}."
            )
        for name in ("queries_features", "queries_embedder"):
            old = getattr(transformer, name)
            new = torch.nn.Embedding(num_queries, old.embedding_dim)
            new.weight.data.copy_(old.weight.data[:num_queries])
            setattr(transformer, name, new)
        self.model.config.num_queries = num_queries

    def _freeze_backbone(self, stages: int) -> None:
        """Freeze patch embedding + the first ``stages`` Swin stages."""
        if stages <= 0:
            return
        encoder = self.model.model.pixel_level_module.encoder
        prefixes = ["embeddings."]
        for i in range(stages):
            prefixes += [f"encoder.layers.{i}.", f"hidden_states_norms.stage{i + 1}."]
        for name, param in encoder.named_parameters():
            if name.startswith(tuple(prefixes)):
                param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        # Fully frozen backbone: keep it in eval mode (no stochastic depth / dropout noise).
        if mode and self.freeze_backbone_stages >= 4:
            self.model.model.pixel_level_module.encoder.eval()
        return self

    def _build_targets(
        self, target: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        Convert semantic segmentation masks into the target format expected by Mask2Former.
        Background (class 0) is not represented as a foreground mask.
        """
        mask_labels = []
        class_labels = []

        for mask in target:
            mask = mask.squeeze(0)
            masks = []
            classes = []

            unique_classes = torch.unique(mask)

            for class_id in unique_classes:
                class_id = int(class_id)
                if class_id == IGNORE_LABEL:
                    # ignored pixels (data.training_classes=evaluated) are in no target mask,
                    # as MMSegmentation does with its ignore index
                    continue

                binary_mask = mask == class_id
                if binary_mask.any():
                    masks.append(binary_mask)
                    classes.append(class_id)

            if masks:
                masks_tensor = torch.stack(masks).float()
                classes_tensor = torch.tensor(
                    classes, dtype=torch.long, device=mask.device
                )
            else:
                masks_tensor = torch.empty(
                    (0, mask.shape[-2], mask.shape[-1]),
                    dtype=torch.float32,
                    device=mask.device,
                )
                classes_tensor = torch.empty(
                    (0,), dtype=torch.long, device=mask.device
                )

            mask_labels.append(masks_tensor)
            class_labels.append(classes_tensor)

        return mask_labels, class_labels

    def _semantic_scores(
        self, outputs, target_size: tuple[int, int]
    ) -> torch.Tensor:
        """
        Convert Mask2Former query predictions into semantic segmentation scores.
        Returns Tensor of shape [B, C, H, W].
        """
        class_queries_logits = outputs.class_queries_logits
        masks_queries_logits = outputs.masks_queries_logits

        # Mask2Former has one additional "no object" class.
        class_probs = torch.softmax(class_queries_logits, dim=-1)
        class_probs = class_probs[..., : self.num_labels]

        # Convert mask logits into probabilities.
        mask_probs = torch.sigmoid(masks_queries_logits)

        # Combine class probabilities and mask probabilities.
        # [B, Q, C] x [B, Q, H, W] -> [B, C, H, W]
        semantic_scores = torch.einsum("bqc,bqhw->bchw", class_probs, mask_probs)

        # Restore original input resolution.
        semantic_scores = F.interpolate(
            semantic_scores,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        return semantic_scores

    def forward(
        self,
        images: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        Args:
            images: Input tensor [B, C, H, W].
            masks: Semantic masks [B, 1, H, W].
        Returns:
            semantic_scores: Tensor [B, num_classes, H, W].
            loss: Mask2Former native loss when masks are provided.
        """
        target_size = (images.shape[-2], images.shape[-1])
        mask_labels, class_labels = None, None

        if masks is not None:
            mask_labels, class_labels = self._build_targets(masks)

        outputs = self.model(
            pixel_values=images,
            mask_labels=mask_labels,
            class_labels=class_labels,
        )

        semantic_scores = self._semantic_scores(outputs, target_size)
        loss = outputs.loss

        return semantic_scores, loss
