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


X_TEST = load_images(t10kImage)
X_TRAIN = load_images(trainImage)
Y_TEST = load_labels(t10kLabel)
Y_TRAIN = load_labels(trainLabel)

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


y_test_OHC = OHC(Y_TEST)
y_train_OHC = OHC(Y_TRAIN)


def forward(X, w1, b1, w2, b2):
    z1 = X @ w1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ w2 + b2
    probs = softmax(z2)
    return a1, probs


def save(w1, b1, w2, b2):
    np.savez("weights.npz", w1=w1, b1=b1, w2=w2, b2=b2)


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


lr = 0.1


def train():
    data = np.load("weights.npz")
    global w1, b1, w2, b2
    w1 = data["w1"]
    b1 = data["b1"]
    w2 = data["w2"]
    b2 = data["b2"]
    order = rng.permutation(len(Y_TRAIN))
    for i in range(0, len(Y_TRAIN), 64):
        chunk = order[i : i + 64]
        images = X_TRAIN[chunk]
        labels = y_train_OHC[chunk]
        a1, probs = forward(images, w1, b1, w2, b2)
        dw1, db1, dw2, db2 = back_prop(images, a1, probs, labels, w2)
        w1 -= lr * dw1
        w2 -= lr * dw2
        b1 -= lr * db1
        b2 -= lr * db2


def accuracy(X, y):
    return np.mean(np.argmax(forward(X, w1, b1, w2, b2)[1], axis=1) == y)


def predict(image):
    x = np.asarray(image, dtype=np.float32).reshape(1, 784)
    probs = forward(x, w1, b1, w2, b2)[1][0]
    top = np.argsort(probs)[::-1][:3]
    return [(int(d), float(probs[d])) for d in top]


def show(image):
    for row in np.asarray(image).reshape(28, 28):
        print("".join("#" if v > 0.5 else " " for v in row))


TRAIN_EPOCHS = 0

data = np.load("weights.npz")
w1, b1, w2, b2 = data["w1"], data["b1"], data["w2"], data["b2"]

for epoch in range(TRAIN_EPOCHS):
    train()
if TRAIN_EPOCHS:
    save(w1, b1, w2, b2)
print(accuracy(X_TEST, Y_TEST))

for i in range(10):
    best = predict(X_TEST[i])[0]
    #print(i, "true", Y_TEST[i], "pred", best[0], f"{best[1]:.3f}")

test_num = np.random.default_rng().integers(low=0, high=10000, size=1)[0]

show(X_TEST[test_num])
print(Y_TEST[test_num], predict(X_TEST[test_num]))
"""
def confuse():
    _, p = forward(X_TEST, w1, b1, w2, b2)
    pos = np.argmax(p, axis=1)
    grid = np.zeros((10, 10), dtype=int)
    np.add.at(grid, (Y_TEST, pos), 1)


confuse()
"""
