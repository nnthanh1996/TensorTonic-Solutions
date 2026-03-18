import numpy as np

def _sigmoid(z):
    """Numerically stable sigmoid implementation."""
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X, y, lr=0.1, steps=1000):
    """
    Train logistic regression via gradient descent.
    Return (w, b).
    """
    # Ensure X, y are numpy array
    X = np.asarray(X)
    y = np.asarray(y).ravel() # Ensure dimension is (N,1)

    m, n = X.shape # m is sample, n is feature

    # Init weight and bias

    w = np.zeros(n)
    b = 0.0

    for _ in range(steps):
        # Linar combination formula
        z = np.dot(X,w) + b 
        # Calculate predict value using sigmoid as activation function
        p = _sigmoid(z)
        # Calculate error vector
        loss = p - y
        # Calculate deriving of w
        dw = (1/m)*np.dot(X.T,loss)
        # Calcualte deriving of b
        db = (1/m)*np.sum(loss)
        w = w - lr*dw 
        b = b - lr*db
    return w, b
    pass