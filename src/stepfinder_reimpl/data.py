"""Nạp feature đã encode (features/<subset>_<split>.pt) và gom batch có padding."""
from __future__ import annotations

import torch


def load_features(path: str, files: list[str] | None, content_dim: int, agent_dim: int):
    """Trả về list dict {name, content [T,dc] fp32, agent [T,dr] fp32, label int}.
    Cắt lấy `content_dim`/`agent_dim` chiều đầu (Matryoshka, như paper/code gốc)."""
    blob = torch.load(path, weights_only=False)
    items = blob["items"]
    names = files if files is not None else sorted(items)
    out = []
    for n in names:
        it = items[n]
        out.append({"name": n,
                    "content": it["content"][:, :content_dim].float(),
                    "agent": it["agent"][:, :agent_dim].float(),
                    "label": int(it["label"])})
        assert 0 <= out[-1]["label"] < out[-1]["content"].shape[0], n
    return out


def collate(batch: list[dict]):
    B = len(batch)
    T = max(x["content"].shape[0] for x in batch)
    dc, dr = batch[0]["content"].shape[1], batch[0]["agent"].shape[1]
    c = torch.zeros(B, T, dc)
    r = torch.zeros(B, T, dr)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for i, x in enumerate(batch):
        L = x["content"].shape[0]
        c[i, :L], r[i, :L], mask[i, :L] = x["content"], x["agent"], True
    y = torch.tensor([x["label"] for x in batch])
    return c, r, mask, y, [x["name"] for x in batch]
