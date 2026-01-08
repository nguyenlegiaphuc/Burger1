import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ive  # <-- Sử dụng hàm ive thay vì iv để ổn định số học
nu = 0.01 / np.pi
N_TERMS = 200

nx_plot, nt_plot = 500, 500
x_plot = np.linspace(-1, 1, nx_plot)
t_plot = np.linspace(0, 1, nt_plot)
X_plot, T_plot = np.meshgrid(x_plot, t_plot)
def burgers_exact_stable(X, T, nu, n_terms):
    """
    Tính nghiệm u(x,t) dùng chuỗi Fourier-Bessel với kỹ thuật
    ổn định số học (dùng hàm ive).
    """
    A = 1.0 / (2 * np.pi * nu)
    
    # Giá trị mẫu số chuẩn hóa I_0(A)/I_0(A) = 1
    denominator = np.ones_like(X)
    
    # Tử số khởi tạo bằng 0
    numerator = np.zeros_like(X)
    
    # Mẫu số chung cho tỷ lệ Bessel ổn định
    ive0_val = ive(0, A)

    print(f"Đang tính toán chuỗi với {n_terms} số hạng...")
    for n in range(1, n_terms + 1):
        # Hệ số suy giảm theo thời gian
        decay = np.exp(- (n**2) * (np.pi**2) * nu * T)
        
        # Tỷ số Bessel ổn định R_n
        ratio_bessel = ive(n, A) / ive0_val
        
        # --- Cộng vào Tử số ---
        # Số hạng: 4*pi*nu * (-1)^(n+1) * n * decay * R_n * sin(n*pi*x)
        term_num = (4 * np.pi * nu) * ((-1)**(n)) * n * decay * ratio_bessel * np.sin(n * np.pi * X)
        numerator += term_num
        
        # --- Cộng vào Mẫu số ---
        # Số hạng: 2 * (-1)^n * decay * R_n * cos(n*pi*x)
        term_den = 2 * ((-1)**n) * decay * ratio_bessel * np.cos(n * np.pi * X)
        denominator += term_den
        
    # Kết quả là thương số
    return numerator / denominator


u_exact = burgers_exact_stable(X_plot, T_plot, nu, N_TERMS)

# Vẽ hình
fig, ax = plt.subplots(figsize=(10, 8))

cmap_style = 'jet' # Hoặc thử 'RdBu_r', 'viridis'
im = ax.imshow(u_exact, interpolation='bicubic', cmap=cmap_style,
               extent=[-1, 1, 0, 1], origin='lower', aspect='auto',
               vmin=-1.0, vmax=1.0) # Cố định thang màu từ -1 đến 1

# Trang trí biểu đồ
ax.set_title(f"Nghiệm Chính Xác Phương Trình Burgers\n(Viscosity $\\nu = {nu:.5f}$)", fontsize=14, pad=15)
ax.set_xlabel("Không gian ($x$)", fontsize=12)
ax.set_ylabel("Thời gian ($t$)", fontsize=12)

# Thêm thanh màu (Colorbar)
cbar = fig.colorbar(im, ax=ax, pad=0.02)
cbar.set_label('Giá trị vận tốc $u(x,t)$', rotation=270, labelpad=15, fontsize=12)

plt.tight_layout()
print("Hoàn tất! Đang hiển thị biểu đồ...")
plt.show()