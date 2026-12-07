"""Unimodal baselines and configurable multimodal classifiers."""
import torch
from torch import nn


def _masked_mean(sequence, attention_mask):
    weights = attention_mask.to(sequence.dtype).unsqueeze(-1)
    return (sequence * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class ImageEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        dimension = int(config["dim"])
        if config.get("image_encoder") == "tiny":
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
            input_dim = 32
            self.pretrained = False
        else:
            from torchvision.models import ResNet18_Weights, resnet18

            self.pretrained = bool(config.get("image_pretrained", True))
            weights = (
                ResNet18_Weights.DEFAULT
                if self.pretrained
                else None
            )
            self.backbone = resnet18(weights=weights)
            input_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        self.backbone_frozen = False
        self.projection = nn.Linear(input_dim, dimension)

    def freeze_pretrained(self):
        if self.pretrained:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            self.backbone_frozen = True

    def forward(self, image):
        return self.projection(self.backbone(image))


class TextEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        dimension = int(config["dim"])
        model_name = config.get("text_encoder", "bert-base-uncased")
        if model_name == "tiny":
            hidden_dim = int(config.get("tiny_hidden_size", 64))
            vocab_size = int(config.get("text_vocab_size", 32768))
            max_length = int(config.get("max_text_len", 64))
            self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
            self.position_embedding = nn.Embedding(max_length, hidden_dim)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=int(config.get("tiny_attention_heads", 4)),
                dim_feedforward=hidden_dim * 2,
                dropout=float(config.get("dropout", 0.1)),
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.backend = None
        else:
            from transformers import AutoModel

            self.backend = AutoModel.from_pretrained(model_name)
            hidden_dim = int(self.backend.config.hidden_size)
            self.embedding = None
            self.position_embedding = None
            self.encoder = None
        self.backend_frozen = False
        self.projection = nn.Linear(hidden_dim, dimension)

    def freeze_pretrained(self):
        if self.backend is not None:
            for parameter in self.backend.parameters():
                parameter.requires_grad = False
            self.backend_frozen = True

    def forward(self, input_ids, attention_mask):
        safe_mask = attention_mask.bool().clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        if self.backend is not None:
            sequence = self.backend(
                input_ids=input_ids, attention_mask=safe_mask.long()
            ).last_hidden_state
        else:
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            embedded = self.embedding(input_ids) + self.position_embedding(positions)
            sequence = self.encoder(
                embedded, src_key_padding_mask=~safe_mask
            )
        sequence = self.projection(sequence)
        pooled = _masked_mean(sequence, attention_mask)
        return sequence, pooled


class MultimodalClassifier(nn.Module):
    """Binary classifier variants sharing the same input/output contract."""

    VARIANTS = {
        "unimodal_image",
        "unimodal_text",
        "simple_concat",
        "cross_attention",
    }

    def __init__(self, variant, config):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown model variant: {variant}")
        self.variant = variant
        self.dimension = int(config["dim"])
        self.freeze_encoders = bool(config.get("freeze_encoders", True))
        self.modality_dropout = float(config.get("modality_dropout", 0.0))
        self.image_encoder = (
            ImageEncoder(config) if variant != "unimodal_text" else None
        )
        self.text_encoder = (
            TextEncoder(config) if variant != "unimodal_image" else None
        )
        self.cross_attention = None
        if variant == "unimodal_image":
            self.head = nn.Linear(self.dimension, 1)
        elif variant == "unimodal_text":
            self.head = nn.Linear(self.dimension, 1)
        elif variant == "simple_concat":
            self.head = nn.Sequential(
                nn.Linear(self.dimension * 2, self.dimension),
                nn.GELU(),
                nn.Dropout(float(config.get("dropout", 0.1))),
                nn.Linear(self.dimension, 1),
            )
        else:
            heads = int(config.get("attention_heads", 4))
            self.cross_attention = nn.MultiheadAttention(
                self.dimension,
                heads,
                dropout=float(config.get("dropout", 0.1)),
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(self.dimension * 3, self.dimension),
                nn.GELU(),
                nn.Dropout(float(config.get("dropout", 0.1))),
                nn.Linear(self.dimension, 1),
            )
        if self.freeze_encoders:
            if self.image_encoder is not None:
                self.image_encoder.freeze_pretrained()
            if self.text_encoder is not None:
                self.text_encoder.freeze_pretrained()

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_encoders:
            if self.image_encoder is not None and self.image_encoder.backbone_frozen:
                self.image_encoder.backbone.eval()
            if self.text_encoder is not None and self.text_encoder.backend_frozen:
                self.text_encoder.backend.eval()
        return self

    def _effective_masks(self, masks):
        image_present = masks["image"].bool()
        text_present = masks["text"].bool()
        if not self.training or self.modality_dropout <= 0:
            return image_present, text_present
        drop_image = image_present & (
            torch.rand_like(image_present, dtype=torch.float32)
            < self.modality_dropout
        )
        drop_text = text_present & (
            torch.rand_like(text_present, dtype=torch.float32)
            < self.modality_dropout
        )
        image_present = image_present & ~drop_image
        text_present = text_present & ~drop_text
        both_missing = ~(image_present | text_present)
        image_present = image_present | (both_missing & masks["image"].bool())
        text_present = text_present | (
            both_missing & ~masks["image"].bool() & masks["text"].bool()
        )
        return image_present, text_present

    def forward(self, inputs, mask):
        image_present, text_present = self._effective_masks(mask)
        batch_size = inputs["input_ids"].shape[0]
        device = inputs["input_ids"].device
        image_vector = torch.zeros(
            batch_size, self.dimension, device=device, dtype=torch.float32
        )
        text_sequence = torch.zeros(
            batch_size,
            inputs["input_ids"].shape[1],
            self.dimension,
            device=device,
            dtype=torch.float32,
        )
        text_vector = torch.zeros_like(image_vector)

        if self.image_encoder is not None:
            encoded_image = self.image_encoder(inputs["image"])
            image_vector = encoded_image * image_present.unsqueeze(-1)
        if self.text_encoder is not None:
            encoded_text, pooled_text = self.text_encoder(
                inputs["input_ids"], inputs["attention_mask"]
            )
            text_sequence = encoded_text * text_present[:, None, None]
            text_vector = pooled_text * text_present.unsqueeze(-1)

        if self.variant in {"unimodal_image", "unimodal_text"}:
            representation = (
                image_vector if self.variant == "unimodal_image" else text_vector
            )
        elif self.variant == "simple_concat":
            representation = torch.cat((image_vector, text_vector), dim=-1)
        else:
            attention_mask = inputs["attention_mask"].bool() & text_present[:, None]
            empty_text = ~attention_mask.any(dim=1)
            if empty_text.any():
                attention_mask = attention_mask.clone()
                attention_mask[empty_text, 0] = True
            attended_text, _ = self.cross_attention(
                image_vector.unsqueeze(1),
                text_sequence,
                text_sequence,
                key_padding_mask=~attention_mask,
                need_weights=False,
            )
            attended_text = attended_text.squeeze(1)
            both_present = image_present & text_present
            attended_text = attended_text * both_present.unsqueeze(-1)
            representation = torch.cat(
                (image_vector, text_vector, attended_text), dim=-1
            )
        return self.head(representation).squeeze(-1)


def build_model(variant, config):
    """Factory kept small so configs and tests use the same model path."""
    return MultimodalClassifier(variant, config)
