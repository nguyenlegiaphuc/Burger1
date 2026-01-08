import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt

n_wires = 3
dev = qml.device("default.qubit", wires=n_wires)

def trainable_block(params):
    for i in range(n_wires):
        qml.RZ(params[i, 0], wires=i)
        qml.RY(params[i, 1], wires=i)
        qml.RZ(params[i, 2], wires=i)
    
    qml.CNOT(wires=[0, 1])
    qml.CNOT(wires=[1, 2])

def data_encoding_block(x):
    for i in range(n_wires):
        qml.RZ(x, wires=i)

@qml.qnode(dev)
def circuit(params, x):
    trainable_block(params[0])
    qml.Barrier(only_visual=True)
    
    data_encoding_block(x)
    qml.Barrier(only_visual=True)
    
    trainable_block(params[1])
    qml.Barrier(only_visual=True)
    
    data_encoding_block(x)
    qml.Barrier(only_visual=True)
    
    trainable_block(params[2])
    qml.Barrier(only_visual=True)
    
    data_encoding_block(x)
    qml.Barrier(only_visual=True)
    
    trainable_block(params[3])
    qml.Barrier(only_visual=True)
    
    return qml.expval(qml.PauliZ(0))

viz_params = np.random.rand(4, n_wires, 3)
viz_x = np.pi / 3

fig, ax = qml.draw_mpl(circuit, decimals=2, style="pennylane")(viz_params, viz_x)
plt.show()