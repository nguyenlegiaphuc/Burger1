# Tên file: circuit.py
import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt

# --- 1. CẤU HÌNH MẠCH ---
n_wires = 2  # Số lượng qubit
dev = qml.device("default.qubit", wires=n_wires)

def layer_block(params):
    """Lớp biến phân: Rotation + Entanglement"""
    # Xoay từng qubit (RZ-RY-RZ)
    for i in range(n_wires):
        qml.RZ(params[i, 0], wires=i)
        qml.RY(params[i, 1], wires=i)
        qml.RZ(params[i, 2], wires=i)

    # Tạo rối (CNOT vòng tròn)
    for i in range(n_wires):
        qml.CNOT(wires=[i, (i + 1) % n_wires])

def encode_block(x):
    """Mã hóa dữ liệu (Data Re-uploading bằng cổng RX)"""
    for i in range(n_wires):
        qml.RX(x, wires=i) 

@qml.qnode(dev)
def circuit(params, x):
    """
    Hàm định nghĩa mạch để vẽ.
    Cấu trúc: (Layer -> Encode) lặp lại + Layer cuối -> Đo
    """
    num_layers = len(params) - 1
    
    # Lặp lại cấu trúc: Layer -> Encode
    for i in range(num_layers):
        layer_block(params[i])
        encode_block(x)
        
    # Layer cuối cùng
    layer_block(params[-1])
    
    # Đo xác suất
    return qml.probs(wires=0)

# --- 2. THIẾT LẬP THAM SỐ ĐỂ VẼ ---
# Lưu ý: Để hình vẽ không quá dài và dễ nhìn, 
# ta chỉ vẽ minh họa với 2 lớp (layers) thay vì 5 lớp như lúc training.
viz_num_layers = 2 

# Tạo tham số ngẫu nhiên giả lập (kích thước: layers+1, n_wires, 3 tham số góc)
viz_params = np.random.rand(viz_num_layers + 1, n_wires, 3)

# Tạo một giá trị x giả lập bất kỳ
viz_x = np.pi / 3 

# --- 3. VẼ VÀ HIỂN THỊ ---
print("Đang khởi tạo hình ảnh mạch lượng tử...")

# Sử dụng qml.draw_mpl để vẽ đồ họa đẹp mắt
# decimals=2: Làm tròn số hiển thị trên các cổng xoay
# style="pennylane": Giao diện chuẩn của PennyLane
fig, ax = qml.draw_mpl(circuit, decimals=2, style="pennylane")(viz_params, viz_x)

# Thêm tiêu đề
plt.title(f"Quantum Neural Network Circuit\n(Minh họa với {viz_num_layers} layers)", fontsize=14, pad=20)

# Hiển thị
plt.show()