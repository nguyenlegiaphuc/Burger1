# Import (Giữ nguyên phần import của bạn)
from Qsun.Qcircuit import *
from Qsun.Qgates import *
from Qsun.Qmeas import *
from Qsun.Qencodes import entangle
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

np.random.seed(42)

def f(x: np.ndarray) -> np.ndarray:
    return -0.5*np.sin(x) + 0.5

def encode(circuit, sample):
    for i in range(len(sample)):
        RZ(circuit, i, sample[i])
    return circuit

def layer(circuit, params):
    for i in range(len(params)):
        RZ(circuit, i, params[i][0])
        RY(circuit, i, params[i][1])
        RZ(circuit, i, params[i][2])
    return circuit

def quantum_neural_network(params, x):
    # Sửa lỗi lấy số layer
    layers = len(params) - 1
    n_wires = len(params[0])
    
    circuit = Qubit(n_wires)
    for i in range(layers):
        circuit = layer(circuit, params[i])
        circuit = encode(circuit, x)
    circuit = layer(circuit, params[-1])
    
    # Đo đạc
    probs = circuit.probabilities()
    # Tính Z expectation value một cách đơn giản cho 1 qubit
    # P(0) - P(1)
    if len(probs) >= 2:
        exp_val = probs[0] - probs[1]
    else:
        exp_val = probs[0] # Trường hợp 1 state
        
    # Scale từ [-1, 1] về [0, 1] để khớp với hàm f(x)
    return (exp_val + 1) / 2

def grad(X_true, y_true, params, v, s, shift, eta, drop_rate, beta1, beta2, eps, iter_num):
    diff = np.zeros(params.shape)
    
    # Tính gradient
    # Để code chạy nhanh hơn, ta tính vector hóa thay vì for loop qua từng điểm dữ liệu bên trong
    # Nhưng để giữ cấu trúc của bạn, mình chỉ sửa lỗi logic
    
    for i in range(len(params)):
        for j in range(len(params[i])):
            for k in range(len(params[i][j])): # Lặp qua từng tham số k
                dropout = np.random.choice([0, 1], p=[1 - drop_rate, drop_rate])
                if dropout == 0:
                    params_1 = params.copy()
                    params_2 = params.copy()
                    
                    # Parameter shift
                    params_1[i][j][k] += shift
                    params_2[i][j][k] -= shift
                    
                    # Tính toán trên toàn bộ tập dữ liệu (nhanh hơn loop từng điểm)
                    # Vectorization:
                    preds = np.array([quantum_neural_network(params, x) for x in X_true])
                    ex_plus = np.array([quantum_neural_network(params_1, x) for x in X_true])
                    ex_subs = np.array([quantum_neural_network(params_2, x) for x in X_true])
                    
                    # Gradient loss: dL/dy = -2(y - pred)
                    diff_loss = -2 * (y_true.flatten() - preds.flatten())
                    
                    # Gradient circuit: dy/dtheta
                    # BỎ SỐ 10* ĐI (Nó làm gradient quá lớn)
                    diff_ex = (ex_plus.flatten() - ex_subs.flatten()) / (2*np.sin(shift))
                    
                    # Tổng hợp gradient (Mean)
                    gradient_val = np.mean(diff_loss * diff_ex)
                    
                    # SỬA LỖI LOGIC: Cộng vào đúng chỉ số [k]
                    diff[i][j][k] = gradient_val

    # Adam optimizer update
    v = beta1 * v + (1 - beta1) * diff
    s = beta2 * s + (1 - beta2) * (diff**2)
    
    # Bias correction (tránh chia 0 ở bước đầu)
    v_bias_corr = v / (1 - beta1 ** (iter_num + 1))
    s_bias_corr = s / (1 - beta2 ** (iter_num + 1))
    
    params -= eta * v_bias_corr / (np.sqrt(s_bias_corr) + eps)
    return params, v, s

# --- CHẠY ---
if __name__ == "__main__":
    # Dữ liệu
    n = 100 # Dùng 20 điểm để chạy cho nhanh (100 điểm rất lâu)
    x = np.linspace(0, 2*np.pi, n)
    y = f(x)
    x = x.reshape((n, 1))
    
    # Cấu hình
    wires = 1 
    layers = 7 # 3 layers là đủ
    params = np.random.rand(layers+1, wires, 3)
    
    loss_history = []
    max_step = 300 # 100 bước là đủ thấy kết quả
    
    v = np.zeros(params.shape)
    s = np.zeros(params.shape)

    print("Đang training...")
    for i in range(max_step):
        # Truyền đúng tham số vào hàm grad
        params, v, s = grad(x, y, params, v, s, 
                           shift=np.pi/2, # Shift pi/2 là chuẩn nhất
                           eta=0.1, 
                           drop_rate=0, 
                           beta1=0.9, beta2=0.999, eps=1e-8, 
                           iter_num=i)
        
        # Đánh giá
        y_preds = np.array([quantum_neural_network(params, xi) for xi in x])
        loss = mean_squared_error(y, y_preds)
        loss_history.append(loss)
        
        if i % 10 == 0:
            print(f"Step {i}: Loss = {loss:.5f}")

    # --- PHẦN BẠN BỊ THIẾU: VẼ HÌNH SO SÁNH ---
    plt.figure(figsize=(10, 5))
    
    # Hình 1: Kết quả dự đoán
    plt.subplot(1, 2, 1)
    plt.scatter(x, y, label='Thực tế (True)', color='red')
    plt.plot(x, y_preds, label='Dự đoán (QNN)', color='blue', linestyle='--')
    plt.title("So sánh Kết quả")
    plt.legend()
    
    # Hình 2: Lịch sử Loss
    plt.subplot(1, 2, 2)
    plt.plot(loss_history)
    plt.title("Lịch sử Loss")
    plt.xlabel("Step")
    
    plt.show()