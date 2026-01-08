import pennylane as qml
from pennylane import numpy as np 
import matplotlib.pyplot as plt

# ==========================================
# 1. CHUẨN BỊ DỮ LIỆU (DATASET)
# ==========================================
# Thiết lập seed để kết quả tái lập được
np.random.seed(42)

def f(x):
    """
    Hàm mục tiêu: y = -0.5*sin(x) + 0.5
    Lưu ý: Fidelity yêu cầu y phải nằm trong khoảng [0, 1] (xác suất).
    Hàm này thỏa mãn điều kiện đó (Min=0, Max=1).
    """
    return -0.5 * np.sin(x) + 0.5

# Tạo dữ liệu training [0, 2pi]
n_samples = 100
X_train = np.linspace(0, 2 * np.pi, n_samples, requires_grad=False)
y_train = f(X_train)

# ==========================================
# 2. XÂY DỰNG MẠCH LƯỢNG TỬ (QNN)
# ==========================================
n_wires = 2  # Số lượng qubit
dev = qml.device("default.qubit", wires=n_wires)

def layer_block(params):
    """Lớp biến phân: Rotation + Entanglement"""
    # Xoay từng qubit
    for i in range(n_wires):
        qml.RZ(params[i, 0], wires=i)
        qml.RY(params[i, 1], wires=i)
        qml.RZ(params[i, 2], wires=i)

    # Tạo rối (CNOT vòng tròn)
    for i in range(n_wires):
        qml.CNOT(wires=[i, (i + 1) % n_wires])

def encode_block(x):
    """Mã hóa dữ liệu (Data Re-uploading)"""
    for i in range(n_wires):
        qml.RX(x, wires=i) # Dùng RX để khác biệt với RZ/RY ở layer

@qml.qnode(dev)
def circuit(params, x):
    """Mạch lượng tử chính"""
    num_layers = len(params) - 1
    
    # Lặp lại cấu trúc: Layer -> Encode
    for i in range(num_layers):
        layer_block(params[i])
        encode_block(x)
        
    # Layer cuối cùng trước khi đo
    layer_block(params[-1])
    
    # [QUAN TRỌNG]: Đo xác suất (Probabilities) thay vì giá trị kỳ vọng
    # Trả về [Prob(|0>), Prob(|1>)] của qubit 0
    return qml.probs(wires=0)

def qnn_predict(params, x):
    """
    Hàm dự đoán:
    Lấy xác suất của trạng thái |1> (phần tử thứ 2 trong mảng probs)
    Giá trị trả về luôn thuộc [0, 1]
    """
    probs = circuit(params, x)
    return probs[1] 

# ==========================================
# 3. ĐỊNH NGHĨA HÀM FIDELITY COST
# ==========================================
def fidelity_cost(params, X, y_target):
    # Dự đoán y_pred cho toàn bộ tập X
    # Stack để chuyển list các tensor thành 1 tensor lớn
    y_pred = np.stack([qnn_predict(params, xi) for xi in X])
    
    # Ký hiệu toán học: p = target, q = prediction
    p = y_target
    q = y_pred
    
    # Công thức Fidelity cho 2 trạng thái qubit thuần khiết:
    # F = ( sqrt(p)*sqrt(q) + sqrt(1-p)*sqrt(1-q) )^2
    # Thêm epsilon (1e-8) để tránh lỗi đạo hàm tại 0
    eps = 1e-8
    fidelity = (np.sqrt(p) * np.sqrt(q + eps) + 
                np.sqrt(1 - p) * np.sqrt(1 - q + eps)) ** 2
    
    # Mục tiêu: Maximize Fidelity => Minimize (1 - Fidelity)
    return 1 - np.mean(fidelity)

# ==========================================
# 4. QUÁ TRÌNH HUẤN LUYỆN (TRAINING)
# ==========================================
num_layers = 5 # Số lớp ẩn
# Khởi tạo tham số ngẫu nhiên
params = np.random.rand(num_layers + 1, n_wires, 3, requires_grad=True)

# Optimizer: Adam thường hội tụ nhanh hơn Gradient Descent thuần
opt = qml.AdamOptimizer(stepsize=0.05)

print("--- Bắt đầu huấn luyện (Fidelity Loss) ---")
cost_history = []
max_steps = 300

for i in range(max_steps):
    # Cập nhật tham số dựa trên hàm fidelity_cost
    params, current_cost = opt.step_and_cost(lambda p: fidelity_cost(p, X_train, y_train), params)
    cost_history.append(current_cost)
    
    if i % 20 == 0:
        # Fidelity = 1 - Cost. Ví dụ Cost 0.01 nghĩa là độ chính xác 99%
        print(f"Step {i:03d}: Cost = {current_cost:.5f} (Fidelity ~ {1-current_cost:.5f})")

print("Huấn luyện hoàn tất!")

# ==========================================
# 5. VẼ BIỂU ĐỒ (VISUALIZATION)
# ==========================================
# Tạo dữ liệu kiểm tra rộng hơn (0 đến 4pi) để xem tính tổng quát
X_test = np.linspace(0, 4 * np.pi, 100, requires_grad=False)
y_pred_test = np.stack([qnn_predict(params, xi) for xi in X_test])

plt.figure(figsize=(14, 6))

# --- Biểu đồ 1: Learning Curve ---
plt.subplot(1, 2, 1)
plt.plot(cost_history, 'g-', linewidth=2, label='Loss (1 - Fidelity)')
plt.title("Hội tụ của hàm Fidelity Loss")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)

# --- Biểu đồ 2: Function Fitting ---
plt.subplot(1, 2, 2)
# Dữ liệu train
plt.scatter(X_train, y_train, label="Training Data (Target)", color="blue", alpha=0.6, s=20)
# Kết quả dự đoán
plt.plot(X_test, y_pred_test, label="QNN Prediction (Fidelity)", color="red", linewidth=2, linestyle='-')
# Đường chuẩn lý thuyết
plt.plot(X_test, f(X_test), label="Lý thuyết (Ground Truth)", color="black", linewidth=1, linestyle='--', alpha=0.5)

plt.title(f"Kết quả khớp hàm với {n_wires} Qubits")
plt.xlabel("x")
plt.ylabel("Probability P(|1>)")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()