import json
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tenure_months: float = Field(ge=0, le=120)
    monthly_spend: float = Field(ge=0, le=5000)
    support_tickets: int = Field(ge=0, le=100)
    active_days: int = Field(ge=0, le=30)
    late_payments: int = Field(ge=0, le=24)


SAMPLE = dict(tenure_months=12, monthly_spend=80, support_tickets=2, active_days=18, late_payments=1)
ROOT = Path(__file__).resolve().parent / "bundles"
VERSIONS = ("v1", "v2")


def network(width):
    return nn.Sequential(nn.Linear(5, width), nn.ReLU(), nn.Linear(width, 1))


class Bundle:
    def __init__(self, directory):
        self.meta = json.loads((directory / "bundle.json").read_text())
        if self.meta["schema"] != Features.model_json_schema() or self.meta["features"] != list(Features.model_fields):
            raise ValueError("Incompatible bundle schema")
        self.net = network(self.meta["params"]["width"])
        self.net.load_state_dict(torch.load(directory / "weights.pt", map_location="cpu", weights_only=True))
        self.net.eval()

    def predict(self, features):
        raw = np.array([getattr(features, key) for key in self.meta["features"]])
        scaled = (raw - self.meta["mean"]) / self.meta["scale"]
        with torch.inference_mode():
            probability = torch.sigmoid(self.net(torch.tensor(scaled, dtype=torch.float32))).item()
        return probability, int(probability >= self.meta["threshold"])
