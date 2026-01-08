import torch
import torch.nn as nn
import pennylane as qml
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import ive  # Hàm Bessel loại 1 biến đổi

# ==========================================
# 1. CẤU HÌNH & THAM SỐ
# ==========================================
torch.manual_seed(42)
np.random.seed(42)

# --- Tham số vật lý ---
# Mục tiêu là giải tại nu = 0.01/pi (rất khó vì shock wave dốc)
# Ta sẽ dùng Curriculum Learning: Bắt đầu từ nu lớn (dễ) -> giảm về nu nhỏ (khó)
TARGET_NU = 0.21 / np.pi
START_NU = 0.5 / np.pi 

# --- Cấu hình Training ---
N_QUBITS = 4
N_LAYERS = 4       
BATCH_SIZE = 128   
EPOCHS_ADAM = 5000 # Tăng epoch để đủ thời gian học từ dễ đến khó
LBFGS_STEPS = 100  # Fine-tuning

# Thiết bị lượng tử
dev = qml.device("default.qubit", wires=N_QUBITS)

# ==========================================
# 2. CHUẨN BỊ DỮ LIỆU
# ==========================================
print(">>> [1/5] Đang tạo dữ liệu lưới...")

# Lưới điểm training
N_x, N_t = 60, 60
x_vals = torch.linspace(-1, 1, N_x)
t_vals = torch.linspace(0, 1, N_t)
X_grid, T_grid = torch.meshgrid(x_vals, t_vals, indexing='xy')

# Dữ liệu Training thô
raw_x_train = X_grid.reshape(-1, 1)
raw_t_train = T_grid.reshape(-1, 1)

# --- Dữ liệu Biên (BC) ---
x_b_val = torch.ones((N_t, 1))
raw_x_bc = torch.cat([x_b_val * -1.0, x_b_val * 1.0])
raw_t_bc = torch.cat([t_vals.reshape(-1, 1), t_vals.reshape(-1, 1)])
raw_u_bc = torch.zeros_like(raw_x_bc) 

# --- Dữ liệu Ban đầu (IC) ---
raw_x_ic = x_vals.reshape(-1, 1)
raw_t_ic = torch.zeros_like(raw_x_ic)
raw_u_ic = -torch.sin(np.pi * raw_x_ic) 

# Chuyển dữ liệu cố định sang tensor
t_ic_tens = raw_t_ic.detach().clone()
x_ic_tens = raw_x_ic.detach().clone()
u_ic_tens = raw_u_ic.detach().clone()
t_bc_tens = raw_t_bc.detach().clone()
x_bc_tens = raw_x_bc.detach().clone()
u_bc_tens = raw_u_bc.detach().clone()

# ==========================================
# 3. MÔ HÌNH HYBRID QUANTUM PINN (Đã Nâng Cấp)
# ==========================================
print(">>> [2/5] Khởi tạo mô hình Quantum PINN Nâng cao...")

@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    x = inputs[:, 0]
    t = inputs[:, 1]
    
    for l in range(N_LAYERS):
        for q in range(N_QUBITS):
            qml.RY(np.pi * x * weights[l, q, 0], wires=q)
            qml.RZ(np.pi * t * weights[l, q, 1], wires=q)
            qml.Rot(weights[l, q, 2], weights[l, q, 3], weights[l, q, 4], wires=q)
        
        if l < N_LAYERS - 1:
            for q in range(N_QUBITS):
                qml.CNOT(wires=[q, (q + 1) % N_QUBITS])
                
    return qml.expval(qml.PauliZ(0))

class HybridQuantumPINN(nn.Module):
    def __init__(self):
        super().__init__()
        # Khởi tạo weights rộng hơn [0, 2pi]
        self.weights = nn.Parameter(torch.rand(N_LAYERS, N_QUBITS, 5) * 2 * np.pi)
        
        # [NÂNG CẤP] Classical Head to hơn để học được shock wave
        self.classical_head = nn.Sequential(
            nn.Linear(1, 50),  # Tăng neuron
            nn.Tanh(),
            nn.Linear(50, 50), # Thêm lớp ẩn
            nn.Tanh(),
            nn.Linear(50, 50), # Thêm lớp ẩn
            nn.Tanh(),
            nn.Linear(50, 1)
        )

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        q_out = quantum_circuit(inputs, self.weights)
        q_out = q_out.view(-1, 1).float()
        return self.classical_head(q_out)

model = HybridQuantumPINN()

# ==========================================
# 4. HÀM TÍNH LOSS & NGHIỆM CHÍNH XÁC (Đã Fix)
# ==========================================
def calculate_loss(model, x, t, x_ic, t_ic, u_ic, x_bc, t_bc, u_bc, current_nu):
    # 1. PDE Loss (Dùng current_nu động)
    u = model(x, t)
    grads = torch.autograd.grad(u, [x, t], grad_outputs=torch.ones_like(u), create_graph=True)
    u_x, u_t = grads[0], grads[1]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    
    f = u_t + (u * u_x) - (current_nu * u_xx)
    loss_pde = torch.mean(f**2)
    
    # 2. IC & BC Loss
    loss_ic = torch.mean((model(x_ic, t_ic) - u_ic)**2)
    loss_bc = torch.mean((model(x_bc, t_bc) - u_bc)**2)
    
    # [NÂNG CẤP] Tăng trọng số biên lên 100 để ép mô hình học biên chuẩn
    return loss_pde + 100.0 * (loss_ic + loss_bc)

def exact_solution_vectorized(X, T, nu, n_terms=100):
    """Đã sửa lỗi chia cho 0"""
    A = 1.0 / (2 * np.pi * nu)
    n = np.arange(1, n_terms + 1).reshape(-1, 1, 1)
    
    decay = np.exp(- (n**2) * (np.pi**2) * nu * T)
    # Thêm epsilon vào mẫu số của ive_ratio nếu cần, nhưng ive(0) thường >= 1
    ive_ratio = ive(n, A) / ive(0, A)
    
    sin_nx = np.sin(n * np.pi * X)
    cos_nx = np.cos(n * np.pi * X)
    
    term_num = (4 * np.pi * nu) * ((-1)**(n + 1)) * n * decay * ive_ratio * sin_nx
    num = np.sum(term_num, axis=0)
    
    term_den = 2 * ((-1)**n) * decay * ive_ratio * cos_nx
    den = 1.0 + np.sum(term_den, axis=0)
    
    # [FIX] Thêm epsilon 1e-8 để tránh RuntimeWarning: divide by zero
    return num / (den + 1e-8)

# ==========================================
# 5. TRAINING (CURRICULUM LEARNING)
# ==========================================
loss_history = []
current_nu = START_NU # Bắt đầu từ bài toán dễ

print(f"\n>>> [3/5] Huấn luyện Adam với Curriculum Learning...")
print(f"    Start Nu: {START_NU:.4f} -> Target Nu: {TARGET_NU:.4f}")

optimizer_adam = torch.optim.Adam(model.parameters(), lr=0.005)

for epoch in range(EPOCHS_ADAM):
    # --- Curriculum Strategy ---
    # Giảm nu từ từ theo hàm mũ
    decay_rate = (TARGET_NU / START_NU) ** (1 / EPOCHS_ADAM)
    current_nu = max(TARGET_NU, current_nu * decay_rate)
    
    optimizer_adam.zero_grad()
    
    # Sampling
    idx = torch.randperm(raw_x_train.shape[0])[:BATCH_SIZE]
    x_batch = raw_x_train[idx].clone().requires_grad_(True)
    t_batch = raw_t_train[idx].clone().requires_grad_(True)
    
    # Tính Loss với current_nu
    loss = calculate_loss(model, x_batch, t_batch, 
                          x_ic_tens, t_ic_tens, u_ic_tens, 
                          x_bc_tens, t_bc_tens, u_bc_tens, 
                          current_nu)
    
    loss.backward()
    optimizer_adam.step()
    loss_history.append(loss.item())
    
    if epoch % 100 == 0:
        print(f"  Epoch {epoch}: Loss = {loss.item():.5f} | Nu = {current_nu:.5f}")

# --- GIAI ĐOẠN L-BFGS (Fine-tuning với Target NU) ---
print(f"\n>>> [4/5] Tinh chỉnh bằng L-BFGS (Nu = {TARGET_NU:.5f})...")
optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), 
                                    lr=0.5, 
                                    max_iter=20, 
                                    history_size=50,
                                    line_search_fn="strong_wolfe")

def closure():
    optimizer_lbfgs.zero_grad()
    idx_lbfgs = torch.randperm(raw_x_train.shape[0])[:500]
    x_full = raw_x_train[idx_lbfgs].clone().requires_grad_(True)
    t_full = raw_t_train[idx_lbfgs].clone().requires_grad_(True)
    
    loss = calculate_loss(model, x_full, t_full, 
                          x_ic_tens, t_ic_tens, u_ic_tens, 
                          x_bc_tens, t_bc_tens, u_bc_tens,
                          TARGET_NU) # Dùng Nu mục tiêu
    loss.backward()
    return loss

for i in range(LBFGS_STEPS):
    loss_lbfgs = optimizer_lbfgs.step(closure)
    loss_history.append(loss_lbfgs.item())
    if i % 10 == 0:
        print(f"  L-BFGS Step {i}: Loss = {loss_lbfgs.item():.6f}")

# ==========================================
# 6. VẼ & SO SÁNH KẾT QUẢ (Đã Fix lỗi Shape)
# ==========================================
print("\n>>> [5/5] Vẽ biểu đồ kết quả...")

nx_plot, nt_plot = 100, 100
x_plot = np.linspace(-1, 1, nx_plot)
t_plot = np.linspace(0, 1, nt_plot)
X_plot, T_plot = np.meshgrid(x_plot, t_plot)

x_tensor = torch.tensor(X_plot.flatten(), dtype=torch.float32).view(-1, 1)
t_tensor = torch.tensor(T_plot.flatten(), dtype=torch.float32).view(-1, 1)

model.eval()
with torch.no_grad():
    u_pred = model(x_tensor, t_tensor).numpy().reshape(nt_plot, nx_plot)

u_ref = exact_solution_vectorized(X_plot, T_plot, TARGET_NU).reshape(nt_plot, nx_plot)

# Vẽ
fig, ax = plt.subplots(2, 2, figsize=(14, 10))

# Contour Plot
h1 = ax[0, 0].imshow(u_pred, interpolation='nearest', cmap='jet', 
                  extent=[-1, 1, 0, 1], origin='lower', aspect='auto', vmin=-1, vmax=1)
ax[0, 0].set_title("Hybrid QPINN Prediction")
plt.colorbar(h1, ax=ax[0, 0])

h2 = ax[0, 1].imshow(u_ref, interpolation='nearest', cmap='jet', 
                  extent=[-1, 1, 0, 1], origin='lower', aspect='auto', vmin=-1, vmax=1)
ax[0, 1].set_title(f"Exact Solution (nu={TARGET_NU:.4f})")
plt.colorbar(h2, ax=ax[0, 1])

# Loss
ax[1, 0].plot(loss_history, color='red')
ax[1, 0].set_yscale('log')
ax[1, 0].set_title("Training Loss History")

# Snapshots (Đã Fix lỗi Shape mismatch)
times = [0.25, 0.5, 0.75]
colors = ['b', 'g', 'm']
x_slice = np.linspace(-1, 1, 100)
ax[1, 1].set_title("Snapshots Comparison")

for t_val, col in zip(times, colors):
    # 1. Exact Solution
    # Reshape input cho broadcasting đúng chuẩn (1, 100)
    x_in = x_slice.reshape(1, -1)
    t_in = np.full_like(x_in, t_val)
    # [QUAN TRỌNG] .flatten() để đưa về 1 chiều (100,)
    u_ex_slice = exact_solution_vectorized(x_in, t_in, TARGET_NU).flatten()
    
    ax[1, 1].plot(x_slice, u_ex_slice, color=col, linestyle='-', alpha=0.6, label=f'Exact t={t_val}')
    
    # 2. Prediction
    t_slice_tens = torch.full((100, 1), t_val, dtype=torch.float32)
    x_slice_tens = torch.tensor(x_slice, dtype=torch.float32).view(-1, 1)
    with torch.no_grad():
        # [QUAN TRỌNG] .flatten() để đưa về 1 chiều (100,)
        u_pred_slice = model(x_slice_tens, t_slice_tens).numpy().flatten()
        
    ax[1, 1].plot(x_slice, u_pred_slice, color=col, linestyle='--', linewidth=2, label=f'Pred t={t_val}')

ax[1, 1].legend(fontsize=8)
ax[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("Hoàn tất!")  