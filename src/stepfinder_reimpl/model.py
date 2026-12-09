"""StepFinder viết lại từ paper (Mục 4, Eq. 1–13, Algorithm 1).

Đây là bản tự viết (sản phẩm (c)), không sao chép code chính thức. Những chỗ
paper không nói rõ, hoặc code chính thức làm khác paper, được đưa thành tùy
chọn trong `StepFinderConfig` để chạy ablation và ghi deviation:

- `pos_bias_len`: "traj" = T của từng trajectory (Eq. 9, mặc định);
  "batch" = độ dài padding của batch (giống code chính thức).
- `diff_on`: multi-scale diff tính trên "final" (H_final, mặc định; giống code)
  hoặc "tfe" (H_out). Paper chỉ viết h_t.
- `tc_detach`: có detach target của temporal consistency hay không. Paper không
  nói; mặc định True (giống code), xem docs/deviations.md.
- `attn_out_proj`: paper viết H_attn = H_out + Attn·V, nhưng 2 head × 32 = 64
  chiều, còn H_out có 128 chiều, nên cần một phép chiếu 64→128 để cộng residual.
  Mặc định True; nếu False thì V chiếu thẳng ra 128 chiều (mỗi head 64 chiều).
- `encoder`: lõi tuần tự của TFE. "bilstm" (paper); "lstm" / "bigru" / "transformer"
  là các biến thể "Encoder" của Bảng 5; "tcn" dùng cho baseline.
- `seq_baseline`: baseline tuần tự của Bảng 2 (Mục 5.4): bỏ ASI, MsDiff, position bias
  và temporal loss, chỉ giữ encoder + cùng MLP chiếu ra logit, train bằng CE.

Các encoder thay thế (paper Mục 5.4: BiGRU 2 lớp; TCN 2 lớp, kernel 3, dilation 2^i;
Transformer 2 lớp encoder, 4 head, positional encoding sinusoid; hidden giữ như
StepFinder) đều cho ra 128 chiều. LSTM một chiều dùng hidden 128 để giữ 128 chiều.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StepFinderConfig:
    content_dim: int = 128
    agent_dim: int = 32
    lstm_hidden: int = 64          # mỗi chiều; đầu ra BiLSTM = 128
    lstm_layers: int = 2
    dropout: float = 0.5
    num_heads: int = 2
    head_dim: int = 32
    alpha: float = 0.1
    beta: float = 0.9
    gamma: float = 0.4
    scales: list[int] = field(default_factory=lambda: [1, 2])
    pos_bias_len: str = "traj"     # "traj" | "batch"
    diff_on: str = "final"         # "final" | "tfe"
    tc_detach: bool = True
    attn_out_proj: bool = True
    # ablation switches (Bảng 5)
    use_tfe: bool = True
    use_asi: bool = True
    use_agent_info: bool = True
    use_msdiff: bool = True
    use_pos_bias: bool = True
    encoder: str = "bilstm"        # "bilstm" | "lstm" | "bigru" | "transformer" | "tcn"
    seq_baseline: bool = False


def sinusoid(T: int, d: int, device) -> torch.Tensor:
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    ang = pos / torch.pow(10000.0, i / d)
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


class TCN(nn.Module):
    """2 khối conv nhân quả (kernel 3, dilation 2^i), residual, ReLU, dropout."""

    def __init__(self, d_in: int, d: int, layers: int, k: int, dropout: float):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.k = k
        self.convs = nn.ModuleList(nn.Conv1d(d, d, k, dilation=2 ** i) for i in range(layers))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.inp(x) * mask.unsqueeze(-1)
        for i, conv in enumerate(self.convs):
            pad = (self.k - 1) * 2 ** i
            y = conv(F.pad(h.transpose(1, 2), (pad, 0))).transpose(1, 2)
            h = (h + self.drop(F.relu(y))) * mask.unsqueeze(-1)
        return h


class TFE(nn.Module):
    """Eq. 2: H_out = LN(Enc(LN(C))), Enc = BiLSTM theo paper; các encoder khác cho Bảng 5
    và baseline. Đầu ra luôn 2 × lstm_hidden = 128 chiều."""

    def __init__(self, cfg: StepFinderConfig):
        super().__init__()
        d = 2 * cfg.lstm_hidden
        self.kind = cfg.encoder
        self.ln_in = nn.LayerNorm(cfg.content_dim)
        drop = cfg.dropout if cfg.lstm_layers > 1 else 0.0
        if self.kind in ("bilstm", "lstm", "bigru"):
            rnn = nn.GRU if self.kind == "bigru" else nn.LSTM
            bi = self.kind != "lstm"
            self.rnn = rnn(cfg.content_dim, cfg.lstm_hidden if bi else d, num_layers=cfg.lstm_layers,
                           batch_first=True, bidirectional=bi, dropout=drop)
        elif self.kind == "transformer":
            self.inp = nn.Linear(cfg.content_dim, d)
            layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=cfg.dropout,
                                               batch_first=True)
            self.tr = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        elif self.kind == "tcn":
            self.tcn = TCN(cfg.content_dim, d, 2, 3, cfg.dropout)
        else:
            raise ValueError(self.kind)
        self.ln_out = nn.LayerNorm(d)

    def forward(self, c: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.ln_in(c)
        T = c.size(1)
        mask = torch.arange(T, device=c.device)[None] < lengths[:, None].to(c.device)
        if self.kind in ("bilstm", "lstm", "bigru"):
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                                       enforce_sorted=False)
            out, _ = self.rnn(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)
        elif self.kind == "transformer":
            h = self.inp(x) + sinusoid(T, self.inp.out_features, c.device)
            out = self.tr(h, src_key_padding_mask=~mask)
        else:
            out = self.tcn(x, mask)
        return self.ln_out(out)


class ASI(nn.Module):
    """Eq. 3–5: multi-head attention với agent bias α·cos(r_i, r_j) + agent gating."""

    def __init__(self, cfg: StepFinderConfig, d: int):
        super().__init__()
        self.h, self.dk = cfg.num_heads, cfg.head_dim
        self.alpha = cfg.alpha
        self.use_agent = cfg.use_agent_info
        inner = self.h * self.dk
        self.q = nn.Linear(d, inner, bias=False)
        self.k = nn.Linear(d, inner, bias=False)
        if cfg.attn_out_proj:
            self.v = nn.Linear(d, inner, bias=False)
            self.o = nn.Linear(inner, d)
        else:
            self.v = nn.Linear(d, d, bias=False)
            self.o = nn.Identity()
        self.gate = nn.Linear(cfg.agent_dim, d)

    def forward(self, x: torch.Tensor, r: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, -1).transpose(1, 2)        # B h T dk
        k = self.k(x).view(B, T, self.h, -1).transpose(1, 2)
        v = self.v(x).view(B, T, self.h, -1).transpose(1, 2)
        e = q @ k.transpose(-1, -2) / self.dk ** 0.5                 # Eq. 3
        if self.use_agent:
            rn = F.normalize(r, dim=-1)
            e = e + self.alpha * (rn @ rn.transpose(1, 2)).unsqueeze(1)  # Eq. 4
        e = e.masked_fill(~mask[:, None, None, :], float("-inf"))
        a = torch.softmax(e, dim=-1)
        ctx = (a @ v).transpose(1, 2).reshape(B, T, -1)
        h = x + self.o(ctx)
        if self.use_agent:                                           # Eq. 5
            m = mask.unsqueeze(-1).float()
            r_bar = (r * m).sum(1) / m.sum(1).clamp(min=1)
            g = torch.sigmoid(self.gate(r_bar))
            h = h * (1 + self.alpha * g.unsqueeze(1))
        return h


def multiscale_diff(h: torch.Tensor, mask: torch.Tensor, scales: list[int]) -> torch.Tensor:
    """Eq. 7–8. D_t^(s) = ||h_t − s·h_{t−1} + (s−1)·h_{t−s}||, chia cho trung bình
    theo trajectory (trên các t có định nghĩa), rồi lấy trung bình theo s.
    Với t < s, D_t^(s) = 0."""
    B, T, _ = h.shape
    out = torch.zeros(B, T, device=h.device, dtype=h.dtype)
    for s in scales:
        d = torch.zeros(B, T, device=h.device, dtype=h.dtype)
        if T > s:
            diff = h[:, s:] - s * h[:, s - 1:T - 1] + (s - 1) * h[:, :T - s]
            d[:, s:] = diff.norm(dim=-1)
        valid = mask.clone()
        valid[:, :s] = False
        n = valid.sum(1, keepdim=True)
        mean = (d * valid).sum(1, keepdim=True) / n.clamp(min=1)
        d = torch.where(n > 0, d / (mean + 1e-6), torch.zeros_like(d)) * valid
        out = out + d
    return out / len(scales)


def position_bias(mask: torch.Tensor, mode: str) -> torch.Tensor:
    """Eq. 9: b_t = −(t−1)/(T−1) với t bắt đầu từ 1 (ở đây chỉ số 0-based t)."""
    B, T = mask.shape
    t = torch.arange(T, device=mask.device, dtype=torch.float32).expand(B, T)
    if mode == "traj":
        L = mask.sum(1, keepdim=True).float()
    elif mode == "batch":
        L = torch.full((B, 1), float(T), device=mask.device)
    else:
        raise ValueError(mode)
    return -(t / (L - 1).clamp(min=1))


class StepFinder(nn.Module):
    def __init__(self, cfg: StepFinderConfig):
        super().__init__()
        self.cfg = cfg
        d = 2 * cfg.lstm_hidden
        self.tfe = TFE(cfg) if cfg.use_tfe else None
        if not cfg.use_tfe:  # "w/o TFE": thay BiLSTM bằng một phép chiếu tuyến tính
            self.proj = nn.Sequential(nn.LayerNorm(cfg.content_dim), nn.Linear(cfg.content_dim, d))
        if cfg.seq_baseline:  # Bảng 2: encoder + MLP, không ASI/MsDiff/PB/TCLoss
            cfg.use_asi = cfg.use_msdiff = cfg.use_pos_bias = False
        self.asi = ASI(cfg, d) if cfg.use_asi else None
        self.mlp = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))  # Eq. 6
        self.tc_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, c: torch.Tensor, r: torch.Tensor, mask: torch.Tensor):
        """c: [B,T,dc], r: [B,T,dr], mask: bool [B,T]. Trả về (logits [B,T] với
        padding = -inf, temporal loss vô hướng, H_final)."""
        mask = mask.bool()
        lengths = mask.sum(1)
        h_out = self.tfe(c, lengths) if self.tfe is not None else self.proj(c)
        m = mask.unsqueeze(-1).float()
        h_out = h_out * m
        h = self.asi(h_out, r, mask) * m if self.asi is not None else h_out

        logits = self.mlp(h).squeeze(-1)
        if self.cfg.use_msdiff:
            src = h if self.cfg.diff_on == "final" else h_out
            logits = logits + self.cfg.beta * multiscale_diff(src, mask, self.cfg.scales)
        if self.cfg.use_pos_bias:
            logits = logits + self.cfg.gamma * position_bias(mask, self.cfg.pos_bias_len)
        logits = logits.masked_fill(~mask, float("-inf"))
        return logits, self.temporal_loss(h, mask), h

    def temporal_loss(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Eq. 12: (1/(T−1)) Σ_{t≥2} ||f(h_{t−1}) − h_t||², trung bình theo batch
        (bỏ qua trajectory có T = 1)."""
        if h.size(1) < 2:
            return h.new_zeros(())
        pred = self.tc_head(h[:, :-1])
        tgt = h[:, 1:].detach() if self.cfg.tc_detach else h[:, 1:]
        pm = mask[:, 1:].float()
        per_step = ((pred - tgt) ** 2).sum(-1) * pm
        n = pm.sum(1)
        keep = n > 0
        if not keep.any():
            return h.new_zeros(())
        return (per_step.sum(1)[keep] / n[keep]).mean()


def total_loss(logits: torch.Tensor, labels: torch.Tensor, tc: torch.Tensor, lam: float):
    """Eq. 11–13: CE trên các step hợp lệ (logits padding đã là -inf) + λ·L_temporal."""
    ce = F.cross_entropy(logits, labels)
    return ce + lam * tc, ce
