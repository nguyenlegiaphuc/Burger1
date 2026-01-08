import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.special import ive

# ==========================================
# 1. TÍNH TOÁN DỮ LIỆU (Giống code trước)
# ==========================================
nu = 0.3183 # Độ nhớt ~ 0.03 (từ 1/10pi)
N_TERMS = 100
nx, nt = 200, 100
x = np.linspace(-1, 1, nx)
t = np.linspace(0, 1, nt)
X, T = np.meshgrid(x, t)

# Hàm tính nghiệm ổn định
def burgers_exact_stable(X, T, nu, n_terms):
    A = 1.0 / (2 * np.pi * nu)
    den = np.ones_like(X)
    num = np.zeros_like(X)
    ive0 = ive(0, A)
    for n in range(1, n_terms + 1):
        decay = np.exp(- (n**2) * (np.pi**2) * nu * T)
        ratio = ive(n, A) / ive0
        num += (4 * np.pi * nu) * ((-1)**(n + 1)) * n * decay * ratio * np.sin(n * np.pi * X)
        den += 2 * ((-1)**n) * decay * ratio * np.cos(n * np.pi * X)
    return num / den

u_exact = burgers_exact_stable(X, T, nu, N_TERMS)

# ==========================================
# 2. VẼ MINH HỌA CỤ THỂ
# ==========================================
fig = plt.figure(figsize=(16, 6))

# --- BIỂU ĐỒ 1: CẮT LÁT THỜI GIAN (2D Slices) ---
# Giúp nhìn thấy hình dạng sóng thay đổi thế nào
ax1 = fig.add_subplot(1, 2, 1)
time_points = [0.0, 0.2, 0.5, 0.9] # Các thời điểm muốn xem

for t_val in time_points:
    idx = (np.abs(t - t_val)).argmin() # Tìm vị trí thời gian gần nhất
    ax1.plot(x, u_exact[idx, :], linewidth=2, label=f'Thời gian t = {t_val}')

ax1.set_title("Góc nhìn Cắt Lát (Snapshots)", fontsize=14)
ax1.set_xlabel("Không gian (x)")
ax1.set_ylabel("Vận tốc u(x)")
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.text(-0.8, 0.8, "Dòng chảy -->", color='red', fontsize=12, fontweight='bold')
ax1.text(0.4, -0.8, "<-- Dòng chảy", color='blue', fontsize=12, fontweight='bold')

# --- BIỂU ĐỒ 2: KHÔNG GIAN 3D (Surface Plot) ---
# Giúp nhìn toàn cảnh độ dốc
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
surf = ax2.plot_surface(X, T, u_exact, cmap='jet', edgecolor='none', alpha=0.9)

ax2.set_title("Góc nhìn 3D Toàn cảnh", fontsize=14)
ax2.set_xlabel('X (Không gian)')
ax2.set_ylabel('T (Thời gian)')
ax2.set_zlabel('u (Vận tốc)')
ax2.view_init(elev=30, azim=-120) # Xoay góc nhìn cho dễ thấy

plt.tight_layout()
plt.show()