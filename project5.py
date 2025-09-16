import numpy as np
import matplotlib.pyplot as plt
from regression_utils import gradient_descent, plot_cost_history, plot_line_1D
from feature_scaling_utils import z_score_normalize_dataset

# load the dataset
def load_data():
    data = np.loadtxt('data/ex1data1.txt', delimiter=',')
    x_train = data[:, 0]
    x_train = x_train.reshape(-1, 1)
    y_train = data[:, 1]
    y_train = y_train.reshape(-1, 1)
    return x_train, y_train
x_train, y_train = load_data()

# plotting data
plt.scatter(x_train, y_train, color='red', marker='x')
plt.xlabel('Population of City in 10,000s') 
plt.ylabel('Profit in $10,000s')
plt.title('Profit vs Population')
plt.show()  

# feature engineering 
x_norm = z_score_normalize_dataset(x_train)

# fitting data
intial_w = np.zeros(x_train.shape[1])
intial_b = 0
w, b, cost_history, w_history, b_history = gradient_descent(x_train, y_train, intial_w, intial_b, 0.01, 10000)
plot_cost_history(cost_history)
plot_line_1D(x_train, y_train, w, b)