# Test sigmoid
import numpy as np

from main import Y_TEST, b1, b2, sigmoid, sigmoid_derivative, w1, w2


def test_sigmoid():
    assert sigmoid(0) == 0.5, "Bad Sigmoid"


def test_sigmoid_derivative():
    assert sigmoid_derivative(0) == 0, "Bad Sigmoid derivative"
    assert sigmoid_derivative(0.5) == 0.25, "Bad Sigmoid derivative"


def test_MNIST_loaded():
    assert np.array_equal(
        Y_TEST[:10], np.array([7, 2, 1, 0, 4, 1, 4, 9, 5, 9])
    ), "Something went wrong loading the labels"


def test_weights_shape():
    assert w1.shape == (784, 128), "Input layer is in the wrong shape"
    assert w2.shape == (128, 10), "Hidden layer is in the wrong shape"
