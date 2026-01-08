import pennylane as qml
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. Cấu hình & Thiết bị
# ==========================================
n_wires = 2           
n_layers = 3          
nu = 0.01 / np.pi     

# Sử dụng interface="torch" để tận dụng sức mạnh tính đạo hàm của PyTorch
dev = qml.device("default.qubit", wires=n_wires)

# ==========================================
# 2. Xây dựng QNN (PyTorch Interface)
# ==========================================
@qml.qnode(dev, interface="torch")
def circuit(x, t, weights):
    # weights shape: (n_layers, n_wires, 3)
    
    for i in range(n_layers):
        # Data Re-uploading: Nhúng dữ liệu x, t vào mạch
        # Chuyển đổi x, t thành góc quay
        qml.RY(x, wires=0)
        qml.RZ(x, wires=0)
        
        qml.RY(t, wires=1)
        qml.RZ(t, wires=1)

        # Entanglement
        qml.CNOT(wires=[0, 1])

        # Variational Layer
        qml.StronglyEntanglingLayers(weights[i], wires=range(n_wires))
        
    return qml.expval(qml.PauliZ(0))

# Hàm wrapper để xử lý Tensor
def u_model(x, t, weights):
    # x, t là các Tensor 0-D (scalars)
    return circuit(x, t, weights)

# ==========================================
# 3. Hàm Loss & Đạo hàm (Physics-Informed)
# ==========================================
def loss_function(weights):
    # --- A. PDE Loss (Phương trình Burgers) ---
    # Tạo dữ liệu training ngẫu nhiên (Collocation points)
    # requires_grad=True là BẮT BUỘC để tính đạo hàm theo x và t
    x_col = torch.rand(15, requires_grad=True) * 2 - 1  # [-1, 1]
    t_col = torch.rand(15, requires_grad=True)          # [0, 1]
    
    loss_pde = 0.0
    
    # Duyệt qua từng điểm dữ liệu
    for i in range(len(x_col)):
        x_val = x_col[i]
        t_val = t_col[i]
        
        # Tính u(x,t)
        u = u_model(x_val, t_val, weights)
        
        # --- TÍNH ĐẠO HÀM BẬC 1 (create_graph=True để tính tiếp bậc 2) ---
        # Đạo hàm u theo x
        u_x = torch.autograd.grad(u, x_val, create_graph=True)[0]
        # Đạo hàm u theo t
        u_t = torch.autograd.grad(u, t_val, create_graph=True)[0]
        
        # --- TÍNH ĐẠO HÀM BẬC 2 ---
        # Đạo hàm của u_x theo x (u_xx)
        u_xx = torch.autograd.grad(u_x, x_val, create_graph=True)[0]
        
        # Phương trình Burgers: u_t + u*u_x - nu*u_xx = 0
        residual = u_t + u * u_x - nu * u_xx
        loss_pde += residual ** 2

    # --- B. Initial Condition (t=0) ---
    # u(x,0) = -sin(pi*x)
    x_ic = torch.linspace(-1, 1, 10)
    loss_ic = 0.0
    for x_val in x_ic:
        # t=0 cố định, không cần grad theo t ở đây
        u_pred = u_model(x_val, torch.tensor(0.0), weights)
        u_true = -torch.sin(np.pi * x_val)
        loss_ic += (u_pred - u_true) ** 2

    # --- C. Boundary Condition (x=-1, 1) ---
    # u(-1,t) = u(1,t) = 0
    t_bc = torch.rand(10)
    loss_bc = 0.0
    for t_val in t_bc:
        u_left = u_model(torch.tensor(-1.0), t_val, weights)
        u_right = u_model(torch.tensor(1.0), t_val, weights)
        loss_bc += u_left**2 + u_right**2

    return loss_pde + 2.0 * loss_ic + 2.0 * loss_bc

# ==========================================
# 4. Huấn luyện (Dùng PyTorch Optimizer)
# ==========================================

# Khởi tạo trọng số dưới dạng PyTorch Tensor có khả năng học (Parameter)
# Shape: (n_layers, 1, n_wires, 3) để khớp với StronglyEntanglingLayers
initial_weights = torch.rand((n_layers, 1, n_wires, 3), requires_grad=True)
opt = torch.optim.Adam([initial_weights], lr=0.05)

print("Bắt đầu huấn luyện Q-PINN (PyTorch Backend)...")
loss_history = []
epochs = 60

for epoch in range(epochs):
    opt.zero_grad()           # Reset gradient cũ
    loss = loss_function(initial_weights) # Tính toán Loss
    loss.backward()           # Lan truyền ngược (Backpropagation)
    opt.step()                # Cập nhật trọng số
    
    loss_history.append(loss.item())
    
    if epoch % 5 == 0:
        print(f"Epoch {epoch:3d} | Loss: {loss.item():.5f}")

# ==========================================
# 5. Hiển thị kết quả
# ==========================================
print("Đang vẽ đồ thị...")
# Chuyển sang chế độ không tính grad để vẽ nhanh hơn
with torch.no_grad():
    x_vals = torch.linspace(-1, 1, 50)
    # Xem kết quả tại t = 0.5
    u_vals = [u_model(x, torch.tensor(0.5), initial_weights).item() for x in x_vals]
    
    plt.figure(figsize=(10, 5))
    plt.plot(x_vals.numpy(), u_vals, 'r-', label="QNN Solution (t=0.5)")
    plt.plot(x_vals.numpy(), -np.sin(np.pi * x_vals.numpy()), 'b--', alpha=0.3, label="Initial Condition")
    plt.title("Burgers' Equation Solved by Quantum Neural Network (PyTorch)")
    plt.xlabel("x")
    plt.ylabel("u(x,t)")
    plt.legend()
    plt.grid(True)
    plt.show()