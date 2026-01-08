import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml

# 1. CẤU HÌNH & SEED
torch.manual_seed(42)
np.random.seed(42)
n_qubits = 4
n_layers = 4  
dev = qml.device("default.qubit", wires=n_qubits)


# 2. MẠCH LƯỢNG TỬ
@qml.qnode(dev, interface='torch')
def quantum_circuit(inputs, weights):
    # Kỹ thuật Data Re-uploading: 
    for i in range(n_layers):
        qml.AngleEmbedding(inputs, wires=range(n_qubits)) 
        qml.StronglyEntanglingLayers(weights[i:i+1], wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    
# 3. FOURIER FEATURE MAPPING 

class FourierFeatureMapping(nn.Module):
    def __init__(self, input_dim=2, mapping_size=16, scale=1.0):
        super().__init__()
        self.register_buffer('B', torch.randn(input_dim, mapping_size) * scale)
    def forward(self, x):
        x_proj = x @ self.B 
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        
# 4. PHƯƠNG TRÌNH BURGERS
def pde_residual(x, t, model, nu=0.01):
    u = model(x, t)
    # Tính đạo hàm tự động
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    # Phương trình Burgers
    residual = u_t + u * u_x - (nu / np.pi) * u_xx
    return residual
def initial_condition(x):
    return -torch.sin(np.pi * x)

# 5. KIẾN TRÚC MÔ HÌNH (ROBUST PINN)
class RobustQuantumPINN(nn.Module):
    def __init__(self):
        super(RobustQuantumPINN, self).__init__()
        # 1. Fourier Mapping
        self.fourier = FourierFeatureMapping(input_dim=2, mapping_size=16, scale=1.0)
        # 2. Classical Pre-net
        self.pre_net = nn.Sequential(
            nn.Linear(32, 20),
            nn.Tanh(),
            nn.Linear(20, n_qubits) 
        )
        # 3. Quantum Layer
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        # 4. Post-net
        self.post_net = nn.Linear(n_qubits, 1)
    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)   
        features = self.fourier(inputs)
        x_pre = self.pre_net(features)
        x_q = torch.tanh(x_pre) * np.pi # Scale [-pi, pi]
        x_out = self.q_layer(x_q)
        u = self.post_net(x_out)
        
        return u
# 6. CHUẨN BỊ TRAINING
x = torch.linspace(-1, 1, 80).view(-1, 1)
t = torch.linspace(0, 1, 40).view(-1, 1)
x.requires_grad = True
t.requires_grad = True

x_train, t_train = torch.meshgrid(x.squeeze(), t.squeeze(), indexing='xy')
x_train = x_train.reshape(-1, 1)
t_train = t_train.reshape(-1, 1)

model = RobustQuantumPINN()

optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
num_epochs = 3000
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

print("Bắt đầu huấn luyện.")
print(f"Bước: {x_train.shape[0]}")

# 7. VÒNG LẶP HUẤN LUYỆN
loss_history = []
x_full = x_train.clone().detach().requires_grad_(True)
t_full = t_train.clone().detach().requires_grad_(True)

for epoch in range(num_epochs):
    model.train()
    # 1. IC Loss 
    u_ic = model(x, torch.zeros_like(x))
    loss_ic = torch.mean((u_ic - initial_condition(x))**2)
    
    # 2. BC Loss
    t_bc = torch.rand(40, 1, requires_grad=True) # Random nhẹ ở biên là ok
    u_left = model(torch.full_like(t_bc, -1), t_bc)
    u_right = model(torch.full_like(t_bc, 1), t_bc)
    loss_bc = torch.mean(u_left**2) + torch.mean(u_right**2)
    
    # 3. PDE Loss 
    res = pde_residual(x_full, t_full, model, nu=0.01)
    loss_pde = torch.mean(res**2)
    # Tổng hợp Loss
    loss = loss_ic + loss_bc + loss_pde
    loss_history.append(loss.item())
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    if epoch % 100 == 0:
        curr_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}/{num_epochs} | Loss: {loss.item():.6f} | LR: {curr_lr:.6f}")

print("Kết Thúc")

def smooth_curve(points, factor=0.9):
    smoothed_points = []
    for point in points:
        if smoothed_points:
            previous = smoothed_points[-1]
            smoothed_points.append(previous * factor + point * (1 - factor))
        else:
            smoothed_points.append(point)
    return smoothed_points
model.eval()

x_test = torch.linspace(-1, 1, 100).view(-1, 1)
t_test = torch.linspace(0, 1, 100).view(-1, 1)
X, T = torch.meshgrid(x_test.squeeze(), t_test.squeeze(), indexing='xy')
X_flat = X.reshape(-1, 1)
T_flat = T.reshape(-1, 1)

with torch.no_grad():
    U_pred = model(X_flat, T_flat).numpy().reshape(100, 100)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))

loss_smooth = smooth_curve(loss_history, factor=0.95)
ax1.plot(loss_smooth, 'r-', lw=2, label='Smoothed Loss')

ax1.set_yscale('log')
ax1.set_title('Training Loss (Smoothed Only)') # Đổi tiêu đề cho phù hợp
ax1.set_xlabel('Epochs')
ax1.set_ylabel('Loss (Log Scale)')
ax1.legend()
ax1.grid(True, alpha=0.3)

cp = ax2.contourf(X.numpy(), T.numpy(), U_pred, 100, cmap='jet')
cbar = fig.colorbar(cp, ax=ax2)
cbar.set_label('u(x,t)')
ax2.set_title("Solution u(x,t) - Robust QNN-PINN")
ax2.set_xlabel('x')
ax2.set_ylabel('t')

plt.tight_layout()
plt.show()

x_snap = torch.linspace(-1, 1, 200).view(-1, 1)
t_snap = torch.full_like(x_snap, 0.5)

with torch.no_grad():
    u_snap = model(x_snap, t_snap).numpy()

plt.figure(figsize=(8, 4))
plt.plot(x_snap.numpy(), u_snap, 'r-', lw=2, label='Predicted at t=0.5')
plt.title('Snapshot check (x vs u)')
plt.xlabel('x')
plt.ylabel('u')
plt.grid(True)
plt.legend()
plt.show()
