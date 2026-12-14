import struct
import numpy as np

t10kImage = "./data/t10k-images-idx3-ubyte"
t10kLabel = "./data/t10k-labels-idx1-ubyte"
trainImage = "./data/train-images-idx3-ubyte"
trainLabel = "./data/train-labels-idx1-ubyte"


def load_images(path):
    with open(path, "rb") as file:
        magic, count, rows, cols = struct.unpack(">IIII", file.read(16))
        assert magic == 2051, f"bad magic {magic}"
        data = np.frombuffer(file.read(), dtype=np.uint8)
        return data.reshape(count, rows * cols).astype(np.float32) / 255.0


def load_labels(path):
    with open(path, "rb") as file:
        magic, count = struct.unpack(">II", file.read(8))
        assert magic == 2049, f"bad magic {magic}"
        return np.frombuffer(file.read(), dtype=np.uint8)


rng = np.random.default_rng(seed=100)


def sigmoid(z):
    return 1 / (1 + np.exp(np.clip(-z, -500, 500)))


# WARNING:THIS SHOULD ONLY TAKE THE ACTIVATION A FROM THE SIGMOID RETURN, NEVER Z
def sigmoid_derivative(a):
    return a * (1 - a)


def softmax(z):
    z_shifted = np.exp(z - np.max(z, axis=1, keepdims=True))
    z_shifted /= np.sum(z_shifted, axis=1, keepdims=True)
    return z_shifted


def OHC(Y):
    mat = np.eye(10)
    return mat[Y]


w1 = rng.standard_normal((784, 128)) * np.sqrt(1 / 784)
w2 = rng.standard_normal((128, 10)) * np.sqrt(1 / 128)
b1 = np.zeros(128)
b2 = np.zeros(10)

X_TEST = load_images(t10kImage)
X_TRAIN = load_images(trainImage)
Y_TEST = load_labels(t10kLabel)
Y_TRAIN = load_labels(trainLabel)

y_test = OHC(Y_TEST)

def forward(X, w1, b1, w2, b2):
    z1 = X @ w1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ w2 + b2
    probs = softmax(z2)
    return a1, probs


def loss(probs, Y_OHC):
    log_prob = np.log(probs + 1e-12)
    return -np.sum(log_prob * Y_OHC) / len(Y_OHC)


def back_prop(X, a1, probs, Y_OHC, w2):
    B = len(X)
    delta2 = probs - Y_OHC
    dw2 = a1.T @ delta2 / B
    db2 = delta2.mean(axis=0)
    delta1 = (delta2 @ w2.T) * sigmoid_derivative(a1)
    dw1 = X.T @ delta1 / B
    db1 = delta1.mean(axis=0)
    return dw1, db1, dw2, db2
