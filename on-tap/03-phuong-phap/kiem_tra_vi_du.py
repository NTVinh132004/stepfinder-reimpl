"""Tính lại các con số trong ví dụ 6 bước trên slide (phần 3.4–3.5).

Chạy: python on-tap/03-phuong-phap/kiem_tra_vi_du.py   (chỉ cần Python chuẩn)
Ví dụ dùng số vô hướng thay cho vector 128 chiều, nên ‖·‖ là giá trị tuyệt đối.
"""
import math

h = [1, 2, 6, 7, 8, 9]            # "trạng thái ẩn" giả định của 6 bước
mlp = [0.1, 0.2, 0.6, 0.8, 0.5, 1.1]  # điểm MLP giả định
beta, gamma, lam = 0.9, 0.4, 0.9  # cấu hình Alg (Bảng 1)
T = len(h)

# Eq. 7: D_t^(s) = ‖h_t − s·h_{t−1} + (s−1)·h_{t−s}‖, gán 0 khi t < s (0-based: t < s)
def diff(s):
    return [0.0 if t < s else abs(h[t] - s * h[t - 1] + (s - 1) * h[t - s]) for t in range(T)]

d1, d2 = diff(1), diff(2)          # s = 1: sai phân bậc một; s = 2: sai phân bậc hai
print("Sai phân bậc một:", d1)
print("Sai phân bậc hai:", d2)

# Eq. 8: chia cho trung bình trên cả T bước (như code gốc: tính cả các số 0 ở đầu), rồi lấy TB theo s
m1, m2 = sum(d1) / T, sum(d2) / T
delta = [(a / m1 + b / m2) / 2 for a, b in zip(d1, d2)]
print("TB bậc một = %.4f, TB bậc hai = %.4f" % (m1, m2))
print("Điểm biến động Δ:", [round(x, 4) for x in delta])

# Eq. 9: b_t = −(t−1)/(T−1), t đánh số từ 1
b = [-(t - 1) / (T - 1) for t in range(1, T + 1)]
print("b(t):", [round(x, 2) for x in b])

# Eq. 10: điểm cuối
final = [l + beta * d + gamma * p for l, d, p in zip(mlp, delta, b)]
for t, (l, d, p, f) in enumerate(zip(mlp, delta, b, final), 1):
    print(f"Bước {t}: MLP {l:.2f} + {beta}×Δ {beta*d:.4f} + {gamma}×b {gamma*p:+.2f} = {f:.4f}")
rank = sorted(range(T), key=lambda i: -final[i])
print("Xếp hạng (bước):", [i + 1 for i in rank])

# Eq. 11: cross-entropy với nhãn đúng là bước 3
z = [math.exp(f) for f in final]
p3 = z[2] / sum(z)
ce = -math.log(p3)
print("Softmax bước 3 = %.3f → CE = −ln(p) = %.3f" % (p3, ce))
print("Tổng loss minh hoạ = %.3f + %.1f × 1.82 = %.2f" % (ce, lam, ce + lam * 1.82))
