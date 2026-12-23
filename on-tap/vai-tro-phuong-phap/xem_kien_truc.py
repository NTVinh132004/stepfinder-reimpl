"""Xem kiến trúc StepFinder chạy thật: kích thước tensor qua từng khối, số tham số,
và hai điểm code gốc khác paper (M2: position bias theo batch; MsDiff với s ≥ 3).

Chạy từ gốc repo (cần dữ liệu đã tải bằng scripts/fetch_data.sh để có code gốc):
    .venv/bin/python on-tap/vai-tro-phuong-phap/xem_kien_truc.py
"""
import os, sys, warnings
import torch

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data", "raw", "StepFinder"))
import model as official                                   # code gốc
from src.stepfinder_reimpl.model import StepFinder, StepFinderConfig  # bản viết lại

torch.manual_seed(0)
B, T = 2, 6
c = torch.randn(B, T, 128)        # nội dung: 128 chiều đầu của Qwen3-Embedding
r = torch.randn(B, T, 32)         # tên tác tử: 32 chiều đầu
mask = torch.ones(B, T)
mask[1, 4:] = 0                   # nhật ký thứ hai chỉ dài 4 bước, 2 bước cuối là padding

print("=== 1. Luồng tensor qua code gốc (B = 2 nhật ký, T_max = 6) ===")
m = official.StepFinder().eval()
shapes = {}
for name in ["tfe", "asi"]:
    getattr(m, name).register_forward_hook(lambda mod, i, o, n=name: shapes.__setitem__(n, tuple(o.shape)))
with torch.no_grad():
    logits, tl = m(c, r, mask)
print(f"  đầu vào   C {tuple(c.shape)}, R {tuple(r.shape)}, mask {tuple(mask.shape)}")
print(f"  TFE       H_out   {shapes['tfe']}   (BiLSTM 64 + 64 = 128)")
print(f"  ASI       H_final {shapes['asi']}")
print(f"  Scoring   logits  {tuple(logits.shape)}, L_temporal = {tl.item():.3f} (vô hướng)")

print("\n=== 2. Số tham số theo khối ===")
for name, mod in [("TFE", m.tfe), ("ASI", m.asi), ("MLP chấm điểm", m.scoring.mlp),
                  ("Đầu temporal", m.scoring.temporal_head)]:
    print(f"  {name:14s} {sum(p.numel() for p in mod.parameters()):>8,}")
print(f"  {'Tổng':14s} {sum(p.numel() for p in m.parameters()):>8,}")

print("\n=== 3. M2: dự đoán của code gốc phụ thuộc nhật ký nằm cùng batch ===")
short = (c[1:, :4], r[1:, :4], torch.ones(1, 4))
long_c = torch.randn(1, 20, 128); long_r = torch.randn(1, 20, 32)
def pad(x, L): return torch.cat([x, x.new_zeros(x.shape[0], L - x.shape[1], *x.shape[2:])], 1)
batch_c = torch.cat([pad(short[0], 20), long_c]); batch_r = torch.cat([pad(short[1], 20), long_r])
batch_m = torch.cat([pad(short[2], 20), torch.ones(1, 20)])
cfg = StepFinderConfig()
mine = StepFinder(cfg).eval()
with torch.no_grad():
    a = m(*short)[0][0, :4]; b = m(batch_c, batch_r, batch_m)[0][0, :4]
    a2 = mine(*short)[0][0, :4]; b2 = mine(batch_c, batch_r, batch_m)[0][0, :4]
print("  code gốc,   nhật ký 4 bước đứng một mình :", [round(x, 3) for x in a.tolist()])
print("  code gốc,   cùng batch với nhật ký 20 bước:", [round(x, 3) for x in b.tolist()])
print("  bản viết lại (T của từng nhật ký), chênh tối đa:", f"{(a2 - b2).abs().max().item():.2e}")

print("\n=== 4. Sai phân đa thang: code gốc chỉ đúng Eq. 7 khi s ≤ 2 ===")
h = [1., 2, 6, 7, 8, 9]; H = torch.tensor(h).view(1, 6, 1)
for s in (1, 2, 3):
    if s == 1: d = H[:, 1:] - H[:, :-1]
    else: d = H[:, s:] - s * H[:, 1:6 - s + 1] + (s - 1) * H[:, :6 - s]
    eq7 = [h[t] - s * h[t - 1] + (s - 1) * h[t - s] for t in range(s, 6)]
    print(f"  s = {s}: code {[round(x) for x in d.view(-1).tolist()]}  Eq. 7 {[round(x) for x in eq7]}")
print("  Paper dùng S = {1, 2} nên lỗi chỉ số với s ≥ 3 không ảnh hưởng kết quả.")
