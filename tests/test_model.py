"""Unit test cho bản reimplement. Chạy: .venv/bin/python -m pytest -q tests"""
import importlib.util
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.stepfinder_reimpl.metrics import compute_metrics, rank_of  # noqa: E402
from src.stepfinder_reimpl.model import (StepFinder, StepFinderConfig,  # noqa: E402
                                         multiscale_diff, position_bias, total_loss)

OFFICIAL = os.path.join(os.environ.get("DATA_DIR", os.path.join(ROOT, "data")), "raw", "StepFinder")


def make_batch(lengths, dc=128, dr=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    T = max(lengths)
    c = torch.randn(len(lengths), T, dc, generator=g)
    r = torch.randn(len(lengths), T, dr, generator=g)
    m = torch.zeros(len(lengths), T, dtype=torch.bool)
    for i, L in enumerate(lengths):
        m[i, :L] = True
        c[i, L:] = 0
        r[i, L:] = 0
    return c, r, m


def test_shapes_and_padding():
    torch.manual_seed(0)
    model = StepFinder(StepFinderConfig()).eval()
    c, r, m = make_batch([5, 9, 1])
    logits, tc, h = model(c, r, m)
    assert logits.shape == (3, 9) and h.shape == (3, 9, 128) and tc.dim() == 0
    assert torch.isinf(logits[~m]).all() and torch.isfinite(logits[m]).all()
    loss, ce = total_loss(logits, torch.tensor([0, 3, 0]), tc, 0.9)
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("mode,same", [("traj", True), ("batch", False)])
def test_batch_independence(mode, same):
    """Với position bias theo T của trajectory (paper), score của một trajectory
    không phụ thuộc vào trajectory khác trong batch; với T của batch (code gốc) thì có."""
    torch.manual_seed(0)
    model = StepFinder(StepFinderConfig(pos_bias_len=mode)).eval()
    c, r, m = make_batch([4, 10])
    with torch.no_grad():
        both, _, _ = model(c, r, m)
        alone, _, _ = model(c[:1, :4], r[:1, :4], m[:1, :4])
    assert torch.allclose(both[0, :4], alone[0], atol=1e-5) == same


def test_position_bias_values():
    m = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    b = position_bias(m, "traj")
    assert torch.allclose(b[0, :3], torch.tensor([0.0, -0.5, -1.0]))
    assert torch.allclose(b[1], torch.tensor([0.0, -0.25, -0.5, -0.75, -1.0]))
    assert torch.allclose(position_bias(m, "batch")[0, :3], torch.tensor([0.0, -0.25, -0.5]))


def test_multiscale_diff_manual():
    h = torch.tensor([[[0.0], [1.0], [3.0], [6.0]]])
    m = torch.ones(1, 4, dtype=torch.bool)
    d = multiscale_diff(h, m, [1, 2])
    d1 = torch.tensor([0, 1, 2, 3.0]); d1[1:] /= d1[1:].mean()        # |h_t - h_{t-1}|
    d2 = torch.tensor([0, 0, 1, 1.0]); d2[2:] /= d2[2:].mean()        # |h_t - 2h_{t-1} + h_{t-2}|
    assert torch.allclose(d[0], (d1 + d2) / 2, atol=1e-5)


def test_temporal_loss_detach():
    torch.manual_seed(0)
    c, r, m = make_batch([6, 3])
    for detach in (True, False):
        model = StepFinder(StepFinderConfig(tc_detach=detach))
        _, tc, h = model(c, r, m)
        g = torch.autograd.grad(tc, h, retain_graph=True)[0]
        # gradient tới h_t (t≥1) qua target chỉ tồn tại khi không detach
        assert (g[0, -1].abs().sum() > 0) == (not detach)


def test_metrics():
    s = torch.tensor([0.1, 0.9, 0.5, 0.3])
    assert rank_of(s, 1) == 1 and rank_of(s, 2) == 2 and rank_of(s, 0) == 4
    res = compute_metrics([(s, 1), (s, 2), (s, 0)])
    assert res["acc"] == pytest.approx(1 / 3)
    assert res["acc@2"] == pytest.approx(2 / 3)
    assert res["mrr@3"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert res["tol1"] == pytest.approx(1.0)         # top-1 = 1; |1-1|, |1-2|, |1-0| đều ≤ 1


@pytest.mark.skipif(not os.path.exists(os.path.join(OFFICIAL, "model.py")),
                    reason="chưa chạy scripts/fetch_data.sh")
def test_matches_official_core():
    """Chép trọng số sang model chính thức (MIT) và so sánh: với β = γ = 0 (tắt
    multi-scale diff và position bias, hai chỗ có khác biệt đã ghi nhận), H_final
    và logits phải trùng nhau trên các step hợp lệ."""
    spec = importlib.util.spec_from_file_location("official_model", os.path.join(OFFICIAL, "model.py"))
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)
    torch.manual_seed(0)
    ours = StepFinder(StepFinderConfig(beta=0.0, gamma=0.0)).eval()
    theirs = off.StepFinder(beta=0.0, gamma=0.0).eval()
    ren = {"tfe.input_ln": "tfe.ln_in", "tfe.bilstm": "tfe.rnn", "tfe.output_ln": "tfe.ln_out",
           "asi.W_Q": "asi.q", "asi.W_K": "asi.k", "asi.W_V": "asi.v", "asi.out_proj": "asi.o",
           "asi.gating": "asi.gate", "scoring.mlp": "mlp", "scoring.temporal_head": "tc_head"}
    sd = {}
    for k, v in theirs.state_dict().items():
        pre = next(p for p in ren if k.startswith(p + "."))
        sd[ren[pre] + k[len(pre):]] = v
    ours.load_state_dict(sd)
    c, r, m = make_batch([7, 3, 10], seed=1)
    with torch.no_grad():
        lo, _, h = ours(c, r, m)
        lt, _ = theirs(c, r, m.float())
        ht = theirs.asi(theirs.tfe(c, m.float()), r, m.float())
    assert torch.allclose(h[m], ht[m], atol=1e-5)
    assert torch.allclose(lo[m], lt[m], atol=1e-5)


def test_encoder_variants_and_baselines_padding_independent():
    """Mọi encoder (Bảng 5) và baseline tuần tự (Bảng 2) không bị padding ảnh hưởng."""
    for enc in ("bilstm", "lstm", "bigru", "transformer", "tcn"):
        for base in (False, True):
            torch.manual_seed(0)
            m = StepFinder(StepFinderConfig(encoder=enc, seq_baseline=base)).eval()
            c, r = torch.randn(2, 6, 128), torch.randn(2, 6, 32)
            mask = torch.ones(2, 6, dtype=torch.bool)
            mask[1, 3:] = False
            logits, _, _ = m(c, r, mask)
            alone, _, _ = m(c[1:, :3], r[1:, :3], mask[1:, :3])
            assert logits.shape == (2, 6)
            assert torch.allclose(logits[1, :3], alone[0], atol=1e-5), (enc, base)
            assert torch.isinf(logits[1, 3:]).all()
