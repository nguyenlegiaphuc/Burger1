import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# Set seed để kết quả giống nhau mỗi lần chạy
torch.manual_seed(42)
np.random.seed(42)

# --- 1. Định nghĩa PDE, IC, BC ---
def pde_residual(x, t, model, nu=0.01):
    x.requires_grad = True
    t.requires_grad = True
    
    u = model(x, t) 
    
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    
    residual = u_t + u * u_x - (nu / np.pi) * u_xx
    return residual

def initial_condition(x):
    return -torch.sin(np.pi * x)

def boundary_condition(x, t):
    return torch.zeros_like(t)

# --- 2. Mô hình Neural Network ---
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.hidden = nn.Sequential(
            nn.Linear(2, 20), nn.Tanh(),
            nn.Linear(20, 20), nn.Tanh(),
            nn.Linear(20, 20), nn.Tanh(),
            nn.Linear(20, 20), nn.Tanh(),
            nn.Linear(20, 1)
        )

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        u = self.hidden(inputs)
        return u

# --- 3. Chuẩn bị dữ liệu ---
x = torch.linspace(-1, 1, 200).view(-1, 1)
t = torch.linspace(0, 1, 100).view(-1, 1)

x_train, t_train = torch.meshgrid(x.squeeze(), t.squeeze(), indexing='xy')
x_train = x_train.reshape(-1, 1)
t_train = t_train.reshape(-1, 1)

model = PINN()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- 4. Huấn luyện ---
print("Bắt đầu huấn luyện...")
num_epochs = 12000
loss_history = []  # <--- [MỚI] List để lưu giá trị loss

for epoch in range(num_epochs):
    model.train()
    
    # Loss IC
    u_pred_ic = model(x, torch.zeros_like(x)) 
    u_true_ic = initial_condition(x)
    loss_ic = torch.mean((u_pred_ic - u_true_ic) ** 2)
    
    # Loss BC
    t_boundary = t 
    u_pred_left = model(torch.full_like(t_boundary, -1), t_boundary)
    u_pred_right = model(torch.full_like(t_boundary, 1), t_boundary)
    bc_target = boundary_condition(torch.full_like(t_boundary, -1), t_boundary)
    loss_bc = torch.mean((u_pred_left - bc_target) ** 2) + \
              torch.mean((u_pred_right - bc_target) ** 2)
    
    # Loss PDE
    residual = pde_residual(x_train, t_train, model)
    loss_pde = torch.mean(residual ** 2)
    
    # Tổng Loss
    loss = loss_ic + loss_bc + loss_pde
    
    # Lưu Loss vào list để vẽ
    loss_history.append(loss.item()) # <--- [MỚI] Lưu loss
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (epoch) % 1000 == 0:
        print(f'Epoch [{epoch}/{num_epochs}], Loss: {loss.item():.6f}')

print("Huấn luyện hoàn tất!")

# ==========================================
# 5. VẼ BIỂU ĐỒ LOSS (HÀM MẤT MÁT)
# ==========================================
plt.figure(figsize=(10, 5))
plt.plot(loss_history, label='Total Loss', color='red')
plt.yscale('log') # Dùng thang log để nhìn rõ sự hội tụ khi loss rất nhỏ
plt.xlabel('Epoch')
plt.ylabel('Loss (Log scale)')
plt.title('Training Loss Progress')
plt.legend()
plt.grid(True, which="both", ls="-", alpha=0.5)
plt.show()

# ==========================================
# 6. VẼ BIỂU ĐỒ CONTOUR
# ==========================================
x_test = torch.linspace(-1, 1, 100).view(-1, 1)
t_test = torch.linspace(0, 1, 100).view(-1, 1)
x_test_mesh, t_test_mesh = torch.meshgrid(x_test.squeeze(), t_test.squeeze(), indexing='xy')
x_test_flat = x_test_mesh.reshape(-1, 1)
t_test_flat = t_test_mesh.reshape(-1, 1)

model.eval()
with torch.no_grad():
    u_pred = model(x_test_flat, t_test_flat).numpy()

u_pred_grid = u_pred.reshape(100, 100)
x_test_np = x_test_mesh.numpy()
t_test_np = t_test_mesh.numpy()

plt.figure(figsize=(12, 4))
cp = plt.contourf(x_test_np, t_test_np, u_pred_grid, levels=250, cmap='jet')
plt.colorbar(cp)
plt.xlabel('x')
plt.ylabel('t')
plt.title("Solution of Burgers' Equation using PINNs (Contour)")
plt.show()

# ==========================================
# 7. VẼ BIỂU ĐỒ SNAPSHOT (t=0.25, 0.5, 0.75)
# ==========================================
snapshots = [0.25, 0.5, 0.75]
plt.figure(figsize=(18, 5))

for i, t_val in enumerate(snapshots):
    x_plot = torch.linspace(-1, 1, 200).view(-1, 1)
    t_plot = torch.full_like(x_plot, t_val)
    
    with torch.no_grad():
        u_pred = model(x_plot, t_plot).numpy()
    
    x_val = x_plot.numpy()
    ax = plt.subplot(1, 3, i + 1)
    ax.plot(x_val, u_pred, 'b--', linewidth=2, label='PINN Solution')
    
    ax.set_title(f'Solution at t = {t_val}', fontsize=14)
    ax.set_xlabel('x')
    ax.set_ylabel('u')
    ax.set_ylim(-1.1, 1.1)
    ax.legend(loc='upper right')
    ax.grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()