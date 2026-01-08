import pennylane as qml
from pennylane import numpy as np 
import matplotlib.pyplot as plt

np.random.seed(42)

def f(x):
    return -0.5 * np.sin(x) + 0.5

n_samples = 100
X_train = np.linspace(0, 2 * np.pi, n_samples, requires_grad=False)
y_train = f(X_train)

n_wires = 2  
dev = qml.device("default.qubit", wires=n_wires)

def layer_block(params):
    for i in range(n_wires):
        qml.RZ(params[i, 0], wires=i)
        qml.RY(params[i, 1], wires=i)
        qml.RZ(params[i, 2], wires=i)

    for i in range(n_wires):
        qml.CNOT(wires=[i, (i + 1) % n_wires])

def encode_block(x):
    for i in range(n_wires):
        qml.RX(x, wires=i)

@qml.qnode(dev)
def circuit(params, x):
    num_layers = len(params) - 1
    for i in range(num_layers):
        layer_block(params[i])
        encode_block(x)
    layer_block(params[-1])
    return qml.probs(wires=0)

def qnn_predict(params, x):
    probs = circuit(params, x)
    return probs[1] 

def mse_cost(params, X, y_target):
    y_pred = np.stack([qnn_predict(params, xi) for xi in X])
    return np.mean((y_target - y_pred) ** 2)

def fidelity_cost(params, X, y_target):
    y_pred = np.stack([qnn_predict(params, xi) for xi in X])
    p = y_target
    q = y_pred
    eps = 1e-8
    fidelity = (np.sqrt(p) * np.sqrt(q + eps) + 
                np.sqrt(1 - p) * np.sqrt(1 - q + eps)) ** 2
    return 1 - np.mean(fidelity)

num_layers = 5 
initial_params = np.random.rand(num_layers + 1, n_wires, 3, requires_grad=True)

params_mse = initial_params.copy()
opt_mse = qml.AdamOptimizer(stepsize=0.05)
history_mse = []

params_fid = initial_params.copy()
opt_fid = qml.AdamOptimizer(stepsize=0.05)
history_fid = []

max_steps = 300

print("Training with MSE...")
for i in range(max_steps):
    params_mse, loss = opt_mse.step_and_cost(lambda p: mse_cost(p, X_train, y_train), params_mse)
    history_mse.append(loss)

print("Training with Fidelity...")
for i in range(max_steps):
    params_fid, loss = opt_fid.step_and_cost(lambda p: fidelity_cost(p, X_train, y_train), params_fid)
    history_fid.append(loss)

X_test = np.linspace(0, 4 * np.pi, 100, requires_grad=False)
y_pred_mse = np.stack([qnn_predict(params_mse, xi) for xi in X_test])
y_pred_fid = np.stack([qnn_predict(params_fid, xi) for xi in X_test])

plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.plot(history_mse, 'r-', linewidth=2, label='MSE Loss')
plt.plot(history_fid, 'b-', linewidth=2, label='Fidelity Loss (1-F)')
plt.title("Loss Convergence Comparison")
plt.xlabel("Step")
plt.ylabel("Cost Value")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.scatter(X_train, y_train, label="Training Data", color="gray", alpha=0.5, s=20)
plt.plot(X_test, f(X_test), 'k--', label="Ground Truth", alpha=0.6)
plt.plot(X_test, y_pred_mse, 'r-', linewidth=2, label="Prediction (MSE)")
plt.plot(X_test, y_pred_fid, 'b-', linewidth=2, label="Prediction (Fidelity)")
plt.title(f"Function Fitting Comparison ({n_wires} Qubits)")
plt.xlabel("x")
plt.ylabel("Probability P(|1>)")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()