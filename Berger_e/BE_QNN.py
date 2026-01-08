import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml

# ==========================================
# 0. CẤU HÌNH & SEED
# ==========================================
torch.manual_seed(42)
np.random.seed(42)

# Cấu hình QNN
n_qubits = 4
n_layers = 5  
dev = qml.device("default.qubit", wires=n_qubits)

# ==========================================
# 1.  (DATA RE-UPLOADING)
# ==========================================
@qml.qnode(dev, interface='torch')
def quantum_circuit(inputs, weights):
    for i in range(n_layers):
        qml.AngleEmbedding(inputs, wires=range(n_qubits)) 
        qml.StronglyEntanglingLayers(weights[i:i+1], wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# ==========================================
# 2. BURGERS Equation
# ==========================================
def pde_residual(x, t, model, nu=0.0001):
    u = model(x, t)
    # Auto_gradient
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    # Burgers
    residual = u_t + u * u_x - (nu / np.pi) * u_xx
    return residual

def initial_condition(x):
    return -torch.sin(np.pi * x)

# ==========================================
# 3. HYBRID
# ==========================================
class EnhancedQuantumPINN(nn.Module):
    def __init__(self):
        super(EnhancedQuantumPINN, self).__init__()
        # Pre-net classic
        self.pre_net = nn.Sequential(
            nn.Linear(2, 10),
            nn.Tanh(),
            nn.Linear(10, n_qubits)
        )
        # Quantum Layer
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        # Post-net classic
        self.post_net = nn.Linear(n_qubits, 1)

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        features = self.pre_net(inputs)
        features_scaled = torch.tanh(features) * np.pi
        q_out = self.q_layer(features_scaled)
        u = self.post_net(q_out)
        return u

# ==========================================
# 4. TRAINING
# ==========================================
x = torch.linspace(-1, 1, 100).view(-1, 1)
t = torch.linspace(0, 1, 50).view(-1, 1)

x.requires_grad = True
t.requires_grad = True

x_train, t_train = torch.meshgrid(x.squeeze(), t.squeeze(), indexing='xy')
x_train = x_train.reshape(-1, 1)
t_train = t_train.reshape(-1, 1)

model = EnhancedQuantumPINN()
optimizer = optim.Adam(model.parameters(), lr=0.005)

# ==========================================
# 5. Epoch
# ==========================================
print("Training...")
num_epochs = 5500 
loss_history = []

for epoch in range(num_epochs):
    model.train()
    
    # Loss IC
    t_ic = torch.zeros_like(x)
    u_pred_ic = model(x, t_ic)
    loss_ic = torch.mean((u_pred_ic - initial_condition(x)) ** 2)
    
    # Loss BC
    t_bc_rand = torch.rand(50, 1)
    t_bc_rand.requires_grad = True
    x_left = torch.full_like(t_bc_rand, -1)
    x_right = torch.full_like(t_bc_rand, 1)
    u_pred_left = model(x_left, t_bc_rand)
    u_pred_right = model(x_right, t_bc_rand)
    loss_bc = torch.mean(u_pred_left ** 2) + torch.mean(u_pred_right ** 2)
    
    # Loss PDE
    idx = np.random.choice(x_train.shape[0], 250, replace=False)
    x_batch = x_train[idx].clone().detach().requires_grad_(True)
    t_batch = t_train[idx].clone().detach().requires_grad_(True)
    
    res = pde_residual(x_batch, t_batch, model, nu=0.01)
    loss_pde = torch.mean(res ** 2)
    
    # Loss Total
    loss = loss_ic + loss_bc + loss_pde
    loss_history.append(loss.item())
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if epoch % 200 == 0:
        print(f"Epoch [{epoch}/{num_epochs}] | Loss: {loss.item():.6f}")

print("Huấn luyện hoàn tất!")

# ==========================================
# 6. Result
# ==========================================

x_test = torch.linspace(-1, 1, 100).view(-1, 1)
t_test = torch.linspace(0, 1, 100).view(-1, 1)
X, T = torch.meshgrid(x_test.squeeze(), t_test.squeeze(), indexing='xy')
X_flat = X.reshape(-1, 1)
T_flat = T.reshape(-1, 1)

model.eval()
with torch.no_grad():
    U_pred = model(X_flat, T_flat).numpy().reshape(100, 100)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))


ax1.plot(loss_history, 'k-', lw=2)
ax1.set_yscale('log')
ax1.set_title('Training Loss Progress')
ax1.set_xlabel('Epochs')
ax1.set_ylabel('Loss (Log Scale)')
ax1.grid(True, alpha=0.3)

cp = ax2.contourf(X.numpy(), T.numpy(), U_pred, 100, cmap='jet')
cbar = fig.colorbar(cp, ax=ax2)
cbar.set_label('u(x,t)')
ax2.set_title("Solution u(x,t) - Enhanced QNN")
ax2.set_xlabel('x')
ax2.set_ylabel('t')

plt.tight_layout()
plt.show()

x_snap = torch.linspace(-1, 1, 200).view(-1, 1)
t_snap = torch.full_like(x_snap, 0.5)
with torch.no_grad():
    u_snap = model(x_snap, t_snap).numpy()

plt.figure(figsize=(8, 4))
plt.plot(x_snap.numpy(), u_snap, 'b-', lw=2, label='Prediction at t=0.5')
plt.title('Snapshot check (x vs u)')
plt.xlabel('x')
plt.ylabel('u')
plt.grid(True)
plt.legend()
plt.show()