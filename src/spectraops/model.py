"""Tiny CPU-friendly neural network."""

import torch
from torch import nn

from spectraops.data import N_FEATURES


def make_model(hidden: int = 24) -> nn.Module:
    return nn.Sequential(nn.Linear(N_FEATURES, hidden), nn.ReLU(), nn.Linear(hidden, 1))


def load_model(path: str = "models/model.pt") -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(int(checkpoint["hidden"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
