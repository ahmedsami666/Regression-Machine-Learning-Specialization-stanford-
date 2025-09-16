import numpy as np
import matplotlib.pyplot as plt
from regression_utils import gradient_descent, plot_cost_history, plot_feature_distributions

X_train = np.array([[2104, 5, 1, 45], [1416, 3, 2, 40], [852, 2, 1, 35]])
y_train = np.array([460, 232, 178])
feature_names = ['x1', 'x2', 'x3', 'x4']

plot_feature_distributions(X_train, y_train, feature_names)

initial_w = np.zeros(X_train.shape[1])
initial_b = 0
iterations = 20
alpha = 5.0e-7
w_final, b_final, cost_history, w_hist, b_hist = gradient_descent(X_train, y_train, initial_w, initial_b, alpha, iterations)
print(f"b,w found by gradient descent: {b_final:0.2f},{w_final} ")
plot_cost_history(cost_history)