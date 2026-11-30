"""Regenerate both approved bundles offline."""
import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from model import Features, ROOT, network


def main():
    rng = np.random.default_rng(42)
    n = 2400
    tenure, spend, tickets, active, late = (
        rng.integers(0, 100, n), rng.uniform(10, 400, n), rng.poisson(2, n),
        rng.integers(0, 31, n), rng.poisson(1, n))
    x = np.column_stack([tenure, spend, tickets, active, late])
    logit = 0.35*tickets + 0.7*late - 0.09*active - 0.018*tenure + 0.003*spend
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    train, test = train_test_split(np.arange(n), stratify=y, test_size=0.25, random_state=42)
    scaler = StandardScaler().fit(x[train])
    inputs = torch.tensor(scaler.transform(x), dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.float32)
    torch.set_num_threads(1)
    for version, width, lr, epochs in [("v1", 8, 0.02, 60), ("v2", 16, 0.012, 80)]:
        torch.manual_seed(42)
        net = network(width)
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        for _ in range(epochs):
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(inputs[train]).flatten(), targets[train])
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            probs = net(inputs[test]).flatten().sigmoid().numpy()
        labels = probs >= 0.5
        metrics = dict(accuracy=accuracy_score(y[test], labels), f1=f1_score(y[test], labels),
                       auc=roc_auc_score(y[test], probs))
        meta = dict(version=version, features=list(Features.model_fields), schema=Features.model_json_schema(),
                    mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), threshold=0.5,
                    params=dict(width=width, lr=lr, epochs=epochs, seed=42), metrics=metrics)
        folder = ROOT / version
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), folder / "weights.pt")
        (folder / "bundle.json").write_text(json.dumps(meta, indent=2))
        print(version, metrics)


if __name__ == "__main__":
    main()
