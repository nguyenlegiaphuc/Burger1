import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
import matplotlib.pyplot as plt
n_wires = 3
n_layers_reupload = 3 
total_param_layers = n_layers_reupload + 1
# Tạo dữ liệu giả
dummy_x = np.pi / 3 
dummy_params = np.random.rand(total_param_layers, n_wires, 3)

# --- CÁC HÀM XÂY DỰNG MẠCH (ĐÃ SỬA LỖI) ---

def qiskit_encode(qc, x_val, n_wires):
    # Dùng barrier để ngăn cách các lớp, giúp hình vẽ dễ nhìn hơn
    qc.barrier(label='Data') 
    for i in range(n_wires):
        qc.rz(x_val, i)
        # Đã xóa dòng qc.set_label gây lỗi
    qc.barrier()

def qiskit_layer(qc, params_layer, n_wires):
    # 1. Rotation gates
    for i in range(n_wires):
        qc.rz(params_layer[i][0], i)
        qc.ry(params_layer[i][1], i)
        qc.rz(params_layer[i][2], i)
        
    # 2. Entanglement (CNOT Linear Chain)
    for i in range(n_wires - 1):
        qc.cx(i, i + 1)

def build_qiskit_circuit():
    qr = QuantumRegister(n_wires, 'q')
    cr = ClassicalRegister(1, 'c') 
    qc = QuantumCircuit(qr, cr)
    
    # --- Xây dựng mạch ---
    
    # Vòng lặp Data Re-uploading
    for i in range(n_layers_reupload):
        qiskit_layer(qc, dummy_params[i], n_wires)
        qiskit_encode(qc, dummy_x, n_wires)
        
    # Lớp biến phân cuối cùng
    qiskit_layer(qc, dummy_params[-1], n_wires)
    
    # Đo đạc
    qc.barrier(label='Measure')
    qc.measure(qr[0], cr[0])
    
    return qc

# --- VẼ MẠCH ---
if __name__ == "__main__":
    circuit = build_qiskit_circuit()
    print("Đang vẽ mạch...")
    fig = circuit.draw(output='mpl', style='iqp', scale=0.8)
    
    plt.show()