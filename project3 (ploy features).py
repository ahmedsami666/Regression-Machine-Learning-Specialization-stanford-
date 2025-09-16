import numpy as np
import matplotlib.pyplot as plt
from feature_scaling_utils import z_score_normalize_dataset
from regression_utils import gradient_descent, plot_cost_history

# data points
x = np.arange(0, 20, 1)
y = np.cos(x/2)

# feature engineering
X = np.array([x, x**2, x**3, x**4, x**5, x**6, x**7, x**8, x**9, x**10, x**11, x**12, x**3]).T
# normalization 
X = z_score_normalize_dataset(X)[0]

# fitting
w_initial = np.zeros(X.shape[1])
b_initial = 0
w, b, cost_history, w_hist, b_hist = gradient_descent(X, y, w_initial, b_initial, alpha=0.239, num_iters=10000)
plot_cost_history(cost_history)

# plot prediction
y_eq = b + w[0]*X[:, 0] + w[1]*X[:, 1] + w[2]*X[:, 2] + w[3]*X[:, 3] + w[4]*X[:, 4] + w[5]*X[:, 5] + w[6]*X[:, 6] + w[7]*X[:, 7] + w[8]*X[:, 8] + w[9]*X[:, 9] + w[10]*X[:, 10] + w[11]*X[:, 11] + w[12]*X[:, 12] 
plt.scatter(X[:, 0], y, color='blue', label='Data points')
plt.plot(X[:, 0], y_eq, color='red', label='Prediction')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Scatter plot of x vs y') 
plt.legend()
plt.show()