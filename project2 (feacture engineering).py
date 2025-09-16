import numpy as np
from regression_utils import gradient_descent, plot_cost_history, predict, plot_feature_distributions
from feature_scaling_utils import z_score_normalize_dataset, normalize_z_score_prediction, plot_z_score_distribution

# Load the dataset
data = np.loadtxt('data/houses.txt', delimiter=',')
x_train = data[:, 0:4]
y_train = data[:, 4]
feature_names = ['Size (sq ft)', 'Bedrooms', 'Floors', 'Age (years)']

# plot features 
plot_feature_distributions(x_train, y_train, feature_names)

#####################################################
# applying gredient descent without feature scaling
# for different learning rates with cost decreasing diffeerently
#####################################################
initial_w = np.zeros(x_train.shape[1])
initial_b = 0.
alpha = 1e-7
iter = 10000
w, b, cost_history, w_history, b_history = gradient_descent(x_train, y_train, initial_w, initial_b, alpha, iter) 
plot_cost_history(cost_history)
## for alpha = 1.0e-7, iters = 10000
# cost: 1374.771637351319
# w [ 0.26314564 -0.00384127 -0.00762605 -0.42023019], b 0.005766121673176049


#####################################################
# after implementing normalization cost decreases faster than before normalization
#####################################################
X_norm, x_mean, x_std = z_score_normalize_dataset(x_train)

# plot features after normalization
plot_z_score_distribution(x_train, y_train, feature_names)

initial_w = np.zeros(x_train.shape[1])
initial_b = 0.
alpha = 1e-1
iter = 2000
w, b, cost_history, w_history, b_history = gradient_descent(X_norm, y_train, initial_w, initial_b, alpha, iter)
plot_cost_history(cost_history)
## for alpha = 1e-1, iters= 2000
# Cost 219.711301764962
# w [110.61335173 -21.47323884 -32.66070323 -37.77938362], b 362.2395199999998


#####################################################
# model prediction (with weights learned from normalized features)
#####################################################
x_house = np.array([1200, 3, 1, 40])
x_house_norm = normalize_z_score_prediction(x_house, x_mean, x_std)
y_hat = predict(x_house_norm, w, b)