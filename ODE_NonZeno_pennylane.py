# ==========================================
# 1. KHAI BÁO THƯ VIỆN
# ==========================================
import pennylane as qml
from pennylane import numpy as np 
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error

# Thiết lập seed
np.random.seed(42)

# ==========================================
# 2. ĐỊNH NGHĨA BÀI TOÁN & DỮ LIỆU
# ==========================================
def f(x):
    """Hàm mục tiêu: y = -0.5*sin(x) + 0.5"""
    return -0.5 * np.sin(x) + 0.5

# Tạo dữ liệu training [0, 2pi]
n_samples = 100
X_train = np.linspace(0, 2 * np.pi, n_samples, requires_grad=False)
y_train = f(X_train)

# ==========================================
# 3. KIẾN TRÚC MẠNG NEURAL LƯỢNG TỬ (QNN)
# ==========================================
n_wires = 1
dev = qml.device("default.qubit", wires=n_wires)
    
def layer_block(params):
    """Lớp biến phân: RZ -> RY -> RZ (General Rotation)"""
    # params shape: (n_wires, 3)
    for i in range(n_wires):
        qml.RZ(params[i, 0], wires=i)
        qml.RY(params[i, 1], wires=i)
        qml.RZ(params[i, 2], wires=i)

def encode_block(x):
    """Mã hóa dữ liệu: RZ(x)"""
    for i in range(n_wires):
        qml.RZ(x, wires=i)

@qml.qnode(dev)
def circuit(params, x):
    """
    Mạch Data Re-uploading:
    Cấu trúc: Layer -> Encode -> Layer -> Encode ... -> Layer (Cuối)
    """
    # params shape: (num_layers + 1, n_wires, 3)
    num_layers = len(params) - 1
    
    # Các lớp lặp lại (Layer + Encode)
    for i in range(num_layers):
        layer_block(params[i])
        encode_block(x)
        
    # Lớp biến phân cuối cùng
    layer_block(params[-1])
    
    # Đo lường giá trị kỳ vọng của Pauli Z
    # Kết quả trả về trong khoảng [-1, 1]
    return qml.expval(qml.PauliZ(0))

def qnn_predict(params, x):
    """
    Hàm dự đoán.
    Chuyển đổi output từ [-1, 1] (của PauliZ) sang [0, 1] để khớp với hàm mục tiêu.
    Công thức gốc của bạn: (outputs + 1) / 2
    """
    exp_val = circuit(params, x)
    return 0.5 * (1 + exp_val)

# ==========================================
# 4. HÀM MẤT MÁT (COST FUNCTION)
# ==========================================
def cost(params, X, y):
    # Dự đoán cho toàn bộ batch X
    # Sử dụng list comprehension hoặc map vì circuit nhận scalar x
    y_pred = np.array([qnn_predict(params, xi) for xi in X])
    
    # Tính Mean Squared Error (MSE)
    return np.mean((y - y_pred) ** 2)

# ==========================================
# 5. KHỞI TẠO THAM SỐ VÀ OPTIMIZER
# ==========================================
num_layers = 7
# Shape: (Layers + 1, Wires, 3 tham số rot)
params = np.random.rand(num_layers + 1, n_wires, 3, requires_grad=True)

# Sử dụng Adam Optimizer có sẵn (thay vì viết tay hàm grad)
opt = qml.AdamOptimizer(stepsize=0.1, beta1=0.9, beta2=0.999, eps=1e-6)

# ==========================================
# 6. VÒNG LẶP HUẤN LUYỆN
# ==========================================
r2_history = []
cost_history = []
max_steps = 300

print("Bắt đầu huấn luyện với PennyLane...")

for i in range(max_steps):
    # Bước cập nhật tham số (tự động tính gradient)
    params, current_cost = opt.step_and_cost(lambda p: cost(p, X_train, y_train), params)
    
    # Lưu lịch sử (để vẽ biểu đồ)
    cost_history.append(current_cost)
    
    # Tính R2 score (chỉ để theo dõi, không dùng gradient ở đây)
    # Convert sang numpy thường để dùng sklearn
    y_pred_current = np.array([qnn_predict(params, xi) for xi in X_train])
    current_r2 = r2_score(y_train, y_pred_current)
    r2_history.append(current_r2)

    if i % 20 == 0:
        print(f"Step {i}: Cost = {current_cost:.5f}, R2 Score = {current_r2:.5f}")

print("Huấn luyện hoàn tất!")

# ==========================================
# 7. VẼ BIỂU ĐỒ KẾT QUẢ
# ==========================================

# 7.1. Biểu đồ Loss
plt.figure(figsize=(10, 5))
plt.plot(cost_history, label='Cost function (MSE)')
plt.title('Quá trình hội tụ (PennyLane)')
plt.xlabel('Iteration')
plt.ylabel('MSE')
plt.legend()
plt.show()

# 7.2. Kiểm tra Extrapolation (Dữ liệu mới [0, 4pi])
X_new = np.linspace(0, 4 * np.pi, 100, requires_grad=False)
y_pred_new = np.array([qnn_predict(params, xi) for xi in X_new])

plt.figure(figsize=(10, 5))
# Dữ liệu train gốc
plt.scatter(X_train, y_train, color='blue', label='Training Data (True)', alpha=0.6)
# Đường dự đoán mở rộng
plt.plot(X_new, y_pred_new, color='red', label='QNN Prediction (Train + Test)', linewidth=2)

plt.title('So sánh Dự đoán QNN PennyLane và Thực tế')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.show()