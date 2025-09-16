import numpy as np
import matplotlib.pyplot as plt 
from regression_utils import plot_cost_history

x_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])   
y_train = np.array([300.0, 500.0, 230.0, 420.0, 570.0, 590.0, 610.0, 720.0, 850.0, 900.0])   

m = x_train.shape[0]

def compute_model_output(X, w, b):
    m = X.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] = w * X[i] + b
    return f_wb

def compute_cost(X, y, w, b):
    m = X.shape[0]
    total_cost = 0
    for i in range(m):
        f_wb_i = X[i] * w + b
        cost = (f_wb_i - y[i]) ** 2
        total_cost += cost
    total_cost = total_cost / (2 * m)
    return total_cost

def compute_gradient(X, y, w, b):
    m = X.shape[0]
    dj_dw = 0
    dj_db = 0
    for i in range(m):
        f_wb_i = X[i] * w + b
        dj_dw_i = (f_wb_i - y[i]) * X[i]
        dj_db_i = f_wb_i - y[i]
        dj_dw += dj_dw_i / m
        dj_db += dj_db_i / m
    return dj_dw, dj_db

def gradient_descent(X, y, w_in, b_in, alpha, num_iters):
    w = w_in
    b = b_in
    w_history = []
    b_history = []
    cost_history = []
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        cost = compute_cost(X, y, w, b)
        w_history.append(w)
        b_history.append(b)
        cost_history.append(cost)
        if i % 1000 == 0:
            print(f"Iteration {i}: Cost {cost}")
    return w, b, w_history, b_history, cost_history 

w_init = 0
b_init = 0
iterations = 10000
tmp_alpha = 1.0e-2
w_final, b_final, w_history, b_history, cost_history = gradient_descent(x_train ,y_train, w_init, b_init, tmp_alpha, iterations)
print(f"(w,b) found by gradient descent:({w_final},{b_final})")
plot_cost_history(cost_history)

# plot prediction 
plt.scatter(x_train, y_train)
y_pred = w_final * x_train + b_final
plt.plot(x_train, y_pred, color='blue', label='Prediction')
plt.xlabel('x')
plt.ylabel('y')
plt.show()