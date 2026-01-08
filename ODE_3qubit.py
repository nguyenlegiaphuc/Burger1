from Qsun.Qcircuit import *
from Qsun.Qgates import *
from Qsun.Qmeas import *
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error

np.random.seed(42)

def f(x: np.ndarray) -> np.ndarray:
    return -0.5*np.sin(x) + 0.5

def encode(circuit, x_val, n_wires):
    # Data Re-uploading: Mã hóa x vào cả 3 qubit
    for i in range(n_wires):
        RZ(circuit, i, x_val)
    return circuit

def layer(circuit, params):
    n_wires = len(params)
    
    # 1. Rotation (Single Qubit Gates)
    for i in range(n_wires):
        RZ(circuit, i, params[i][0])
        RY(circuit, i, params[i][1])
        RZ(circuit, i, params[i][2])
        
    # 2. Entanglement (CNOT Gates)
    # Cấu trúc: Linear Chain (Nearest Neighbor)
    # 0 -> 1, 1 -> 2
    for i in range(n_wires - 1):
        CNOT(circuit, i, i + 1)
        
    # Nếu muốn tăng độ rối (Ring Topology), bỏ comment dòng dưới:
    # CNOT(circuit, n_wires - 1, 0) 
        
    return circuit

def quantum_neural_network(params, x):
    layers = len(params) - 1
    n_wires = len(params[0])
    
    circuit = Qubit(n_wires)
    
    for i in range(layers):
        circuit = layer(circuit, params[i])
        circuit = encode(circuit, x, n_wires)
    
    circuit = layer(circuit, params[-1])
    
    # Đo đạc
    probs = circuit.probabilities()
    # Với 3 qubit, probs có kích thước 2^3 = 8
    # [P000, P001, P010, P011, P100, P101, P110, P111]
    
    # Tính giá trị kỳ vọng <Z0> (Đo trên Qubit 0)
    # Trong biểu diễn Big-Endian, Qubit 0 là bit đầu tiên bên trái.
    # Nửa đầu mảng (index 0-3) là trạng thái |0xx>
    # Nửa sau mảng (index 4-7) là trạng thái |1xx>
    
    if len(probs) >= 2:
        half = len(probs) // 2
        p_zero = np.sum(probs[:half]) # Tổng xác suất q0 = |0>
        p_one = np.sum(probs[half:])  # Tổng xác suất q0 = |1>
        exp_val = p_zero - p_one
    else:
        exp_val = 0
        
    return (exp_val + 1) / 2

def grad(X_true, y_true, params, v, s, shift, eta, drop_rate, beta1, beta2, eps, iter_num):
    diff = np.zeros(params.shape)
    
    # Loop qua 3 qubit
    for i in range(len(params)):          
        for j in range(len(params[i])):   
            for k in range(len(params[i][j])): 
                
                dropout = np.random.choice([0, 1], p=[1 - drop_rate, drop_rate])
                if dropout == 0:
                    params_1 = params.copy()
                    params_2 = params.copy()
                    
                    params_1[i][j][k] += shift
                    params_2[i][j][k] -= shift
                    
                    # Vectorization
                    preds = np.array([quantum_neural_network(params, x) for x in X_true])
                    ex_plus = np.array([quantum_neural_network(params_1, x) for x in X_true])
                    ex_subs = np.array([quantum_neural_network(params_2, x) for x in X_true])
                    
                    diff_loss = -2 * (y_true.flatten() - preds.flatten())
                    diff_ex = (ex_plus.flatten() - ex_subs.flatten()) / (2*np.sin(shift))
                    
                    gradient_val = np.mean(diff_loss * diff_ex)
                    diff[i][j][k] = gradient_val

    # Adam Update
    v = beta1 * v + (1 - beta1) * diff
    s = beta2 * s + (1 - beta2) * (diff**2)
    v_bias_corr = v / (1 - beta1 ** (iter_num + 1))
    s_bias_corr = s / (1 - beta2 ** (iter_num + 1))
    params -= eta * v_bias_corr / (np.sqrt(s_bias_corr) + eps)
    return params, v, s

# --- CHẠY ---
if __name__ == "__main__":
    n = 100 
    x = np.linspace(0, 2*np.pi, n)
    y = f(x)
    x = x.reshape((n, 1))
    
    # CẤU HÌNH 3 QUBITS
    wires = 3          
    layers = 3        
    
    params = np.random.rand(layers+1, wires, 3)
    
    loss_history = []
    max_step = 300 
    
    v = np.zeros(params.shape)
    s = np.zeros(params.shape)

    print(f"Training với {wires} qubits (Hilbert dim = 8)...")
    
    for i in range(max_step):
        params, v, s = grad(x, y, params, v, s, 
                           shift=np.pi/2, 
                           eta=0.05, 
                           drop_rate=0.0, 
                           beta1=0.9, beta2=0.999, eps=1e-8, 
                           iter_num=i)
        
        y_preds = np.array([quantum_neural_network(params, xi) for xi in x])
        loss = mean_squared_error(y, y_preds)
        loss_history.append(loss)
        
        if i % 10 == 0:
            print(f"Step {i}: Loss = {loss:.5f}")

    # Vẽ hình
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(x, y, label='True', color='red')
    plt.plot(x, y_preds, label='QNN (3 Qubits)', color='blue', linestyle='--')
    plt.title(f"Kết quả 3 Qubit (Loss={loss:.4f})")
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(loss_history)
    plt.title("Lịch sử Loss")
    plt.xlabel("Step")
    plt.show()