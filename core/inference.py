"""EfficientNet-B0 preprocessing, prediction and the 4-class score chart.

Architecture/preprocessing mirror Skin_Model_Done.ipynb exactly (torchvision, not timm):
    efficientnet_b0 -> classifier[1] = Sequential(Dropout(0.4), Linear(1280, 4))
    Resize(224,224) -> ToTensor -> Normalize(ImageNet mean/std), RGB
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import plotly.graph_objects as go
from PIL import Image

import config


@dataclass
class Prediction:
    top_class: str
    confidence: float
    scores: dict[str, float]            # class name -> probability (0-1)
    low_confidence: bool = False
    ordered: list[tuple[str, float]] = field(default_factory=list)


@lru_cache(maxsize=1)
def _load():
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Sequential(
        nn.Dropout(config.DROPOUT),
        nn.Linear(model.classifier[1].in_features, len(config.CLASS_NAMES)),
    )
    state = torch.load(config.MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)          # strict: fails loudly on any architecture mismatch
    model.eval()
    tf = transforms.Compose([
        transforms.Resize(config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(list(config.NORM_MEAN), list(config.NORM_STD)),
    ])
    return model, tf


def predict(img: Image.Image) -> Prediction:
    import torch

    model, tf = _load()
    x = tf(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].tolist()
    scores = {name: float(p) for name, p in zip(config.CLASS_NAMES, probs)}
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top, conf = ordered[0]
    return Prediction(top, conf, scores, conf < config.LOW_CONFIDENCE_THRESHOLD, ordered)


def score_chart(pred: Prediction) -> go.Figure:
    """Horizontal bar chart of all 4 class probabilities, top class highlighted."""
    names = [config.DISPLAY_NAMES[c] for c in config.CLASS_NAMES]
    vals = [pred.scores[c] * 100 for c in config.CLASS_NAMES]
    colors = ["#141E46" if c == pred.top_class else "#E8D5E0" for c in config.CLASS_NAMES]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h", marker_color=colors,
        marker_line_color=["#0F173A" if c == pred.top_class else "#D4BAC9" for c in config.CLASS_NAMES],
        marker_line_width=1,
        text=[f"{v:.1f}%" for v in vals], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="EfficientNet-B0 Class Probabilities", x=0.02, font=dict(size=15, color="#141E46")),
        xaxis=dict(range=[0, 118], title="Confidence (%)", gridcolor="#F3E2EA", zerolinecolor="#E8D2DC"),
        yaxis=dict(autorange="reversed"),
        height=290, margin=dict(l=16, r=36, t=48, b=40),
        plot_bgcolor="#FFF9FB", paper_bgcolor="#FFF9FB",
        font=dict(family="Plus Jakarta Sans, sans-serif", size=13, color="#141E46"),
    )
    return fig
