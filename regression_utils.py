import numpy as np
import matplotlib.pyplot as plt

def predict(X, w, b):
    f = np.dot(X, w) + b
    return f

def compute_cost(X, y, w, b):
    m = X.shape[0]
    cost = 0
    for i in range(m):
        f_wb = predict(X[i], w, b)
        cost += (f_wb - y[i]) ** 2
    cost = cost / (2 * m)
    return cost

def compute_gradient(X, y, w, b):
    dj_dw = np.zeros(w.shape)
    dj_db = 0
    m, n = X.shape
    for i in range(m):
        f_wb = predict(X[i], w, b)
        dj_db += f_wb - y[i]
        for j in range(n):
            dj_dw[j] += (f_wb - y[i]) * X[i, j]
    dj_db /= m
    dj_dw /= m  
    return dj_dw, dj_db

def gradient_descent(X, y, w_in, b_in, alpha, num_iters):
    w = w_in
    b = b_in
    cost_history = []
    w_history = []
    b_history = []
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        cost = compute_cost(X, y, w, b)
        cost_history.append(cost)
        w_history.append(w)
        b_history.append(b)
        if i % 1 == 0:
            print(f"Iteration {i}: Cost {cost}, w {w}, b {b}")    
    return w, b, cost_history, w_history, b_history

def plot_cost_history(cost_history):
    plt.plot(range(len(cost_history)), cost_history)
    plt.xlabel('Iteration')
    plt.ylabel('Cost')
    plt.title('Cost History over Iterations')
    plt.show()

def plot_line_1D(x, y, w, b):
    plt.scatter(x, y, color='red', marker='x', label='Data')
    y_pred = w * x + b
    plt.plot(x, y_pred, color='blue', label='Prediction')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()

# plot feature distributions
def plot_feature_distributions(x, y, feature_names):
    plt.figure(figsize=(10, 8))
    if len(feature_names) == 1:
        plt.subplot(2, 2, 1)
        plt.scatter(x, y, marker='x', c='r')
        plt.xlabel(feature_names[0])
        plt.ylabel('y')
        plt.title(f'{feature_names[0]} vs y')
    else:
        for i in range(len(feature_names)):
            plt.subplot(2, 2, i + 1)
            plt.scatter(x[:, i], y, marker='x', c='r')
            plt.xlabel(feature_names[i])
            plt.ylabel('y')
            plt.title(f'{feature_names[i]} vs y')
    plt.tight_layout()
    plt.show()