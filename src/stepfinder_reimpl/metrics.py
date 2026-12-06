"""Metric của Who&When/StepFinder: Accuracy, Acc@K, MRR@3, Tolerance Acc ±δ.

Tính trên từng trajectory từ vector score (padding = -inf). Khi score bằng nhau,
step có chỉ số nhỏ hơn được xếp trước (sắp xếp ổn định), để kết quả tất định.
"""
from __future__ import annotations

import torch


def rank_of(scores: torch.Tensor, label: int) -> int:
    """Hạng (1-based) của step đúng trong một trajectory."""
    order = torch.sort(scores, descending=True, stable=True).indices
    return int((order == label).nonzero()[0, 0]) + 1


def compute_metrics(per_traj: list[tuple[torch.Tensor, int]]) -> dict:
    n = len(per_traj)
    if n == 0:
        return {}
    acc = {k: 0 for k in (1, 2, 3)}
    tol = {d: 0 for d in range(1, 6)}
    mrr = 0.0
    for scores, y in per_traj:
        r = rank_of(scores, y)
        top1 = int(torch.sort(scores, descending=True, stable=True).indices[0])
        for k in acc:
            acc[k] += r <= k
        mrr += 1.0 / r if r <= 3 else 0.0
        for d in tol:
            tol[d] += abs(top1 - y) <= d
    return {"n": n, "acc": acc[1] / n, "acc@2": acc[2] / n, "acc@3": acc[3] / n,
            "mrr@3": mrr / n, **{f"tol{d}": tol[d] / n for d in tol}}
