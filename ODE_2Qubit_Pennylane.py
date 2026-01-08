
import pennylane as qml
from pennylane import numpy as np 
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# Thiết lập seed để kết quả ổn định
np.random.seed(42)

# ==========================================
# ĐỊNH NGHĨA BÀI TOÁN & DỮ LIỆU
# ==========================================
def f(x):
    """Hàm mục tiêu: y = -0.5*sin(x) + 0.5"""
    return -0.5 * np.sin(x) + 0.5

# Tạo dữ liệu training [0, 2pi]
n_samples = 100
X_train = np.linspace(0, 2 * np.pi, n_samples, requires_grad=False)
y_train = f(X_train)

# ==========================================
# KIẾN TRÚC MẠNG NEURAL LƯỢNG TỬ (SCALABLE)
# ==========================================
# Bạn có thể đổi số này thành 2, 4, 10 tùy ý
n_wires = 2  
dev = qml.device("default.qubit", wires=n_wires)

def layer_block(params):
    """Lớp biến phân: Rotation + Entanglement"""
    # 1. Xoay từng qubit (Rotation)
    for i in range(n_wires):
        qml.RZ(params[i, 0], wires=i)
        qml.RY(params[i, 1], wires=i)
        qml.RZ(params[i, 2], wires=i)

    # 2. Tạo rối (Entanglement) - Cấu trúc vòng tròn (Ring)
    # Code này tự động nối dây cho dù bạn dùng bao nhiêu qubit
    for i in range(n_wires):
        qml.CNOT(wires=[i, (i + 1) % n_wires])

def encode_block(x):
    """Mã hóa dữ liệu vào tất cả qubit"""
    for i in range(n_wires):
        qml.RZ(x, wires=i)

@qml.qnode(dev)
def circuit(params, x):
    """Mạch Data Re-uploading"""
    num_layers = len(params) - 1
    
    # Lặp lại cấu trúc Layer -> Encode
    for i in range(num_layers):
        layer_block(params[i])
        encode_block(x)
        
    layer_block(params[-1])
    
    # Đo lường tất cả các qubit
    return [qml.expval(qml.PauliZ(i)) for i in range(n_wires)]

def qnn_predict(params, x):
    """Hàm dự đoán và xử lý kết quả đo"""
    exp_vals = circuit(params, x)
    
    # [FIX QUAN TRỌNG]: Dùng np.stack để tránh lỗi 'ArrayBox'
    # Chuyển list các hộp ArrayBox thành 1 mảng PennyLane Array
    vals_arr = np.stack(exp_vals)
    
    # Lấy trung bình cộng các qubit (Global strategy)
    mean_val = np.mean(vals_arr)
    
    # Rescale từ [-1, 1] về [0, 1]
    return 0.5 * (1 + mean_val)

# ==========================================
# HÀM MẤT MÁT (COST FUNCTION)
# ==========================================
def cost(params, X, y):
    # Dự đoán cho từng điểm dữ liệu
    y_pred_list = [qnn_predict(params, xi) for xi in X]
    
    # [FIX QUAN TRỌNG]: Dùng np.stack để gộp kết quả
    y_pred = np.stack(y_pred_list)
    
    # Tính Mean Squared Error (MSE)
    return np.mean((y - y_pred) ** 2)

# ==========================================
# KHỞI TẠO VÀ HUẤN LUYỆN
# ==========================================
num_layers = 5  # Số lớp ẩn
# Khởi tạo tham số ngẫu nhiên (Layers+1, n_wires, 3)
params = np.random.rand(num_layers + 1, n_wires, 3, requires_grad=True)

# Optimizer
opt = qml.AdamOptimizer(stepsize=0.1, beta1=0.9, beta2=0.999, eps=1e-6)

print(f"--- Bắt đầu huấn luyện với {n_wires} Qubits ---")
cost_history = []
max_steps = 300  # Số bước huấn luyện

for i in range(max_steps):
    # Bước cập nhật trọng số & tính Cost
    params, current_cost = opt.step_and_cost(lambda p: cost(p, X_train, y_train), params)
    cost_history.append(current_cost)
    
    if i % 20 == 0:
        print(f"Step {i:03d}: Cost = {current_cost:.5f}")

print("Huấn luyện hoàn tất!")

# ==========================================
# VẼ BIỂU ĐỒ (VISUALIZATION)
# ==========================================
# Tạo dữ liệu kiểm tra rộng hơn (0 đến 4pi) để xem khả năng tổng quát hóa
X_new = np.linspace(0, 4 * np.pi, 100, requires_grad=False)
y_pred_new = np.stack([qnn_predict(params, xi) for xi in X_new])

# Thiết lập khung vẽ 2 biểu đồ
plt.figure(figsize=(14, 5))

# --- BIỂU ĐỒ 1: HÀM MẤT MÁT (MSE) ---
plt.subplot(1, 2, 1)
plt.plot(cost_history, 'b-', linewidth=2)
plt.title("Hàm mất mát (Training Loss)")
plt.xlabel("Bước (Iteration)")
plt.ylabel("MSE Cost")
plt.grid(True, linestyle='--', alpha=0.6)

# --- BIỂU ĐỒ 2: KẾT QUẢ DỰ ĐOÁN ---
plt.subplot(1, 2, 2)
# Vẽ dữ liệu gốc (Train)
plt.scatter(X_train, y_train, label="Dữ liệu học (Train)", color="blue", alpha=0.5)
# Vẽ đường dự đoán (Prediction)
plt.plot(X_new, y_pred_new, label="Dự đoán (AI)", color="red", linewidth=2)

plt.title(f"Kết quả dự đoán với {n_wires} Qubits")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()