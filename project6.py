import numpy as np 
from regression_utils import plot_feature_distributions, gradient_descent, plot_cost_history, plot_line_1D
from feature_scaling_utils import z_score_normalize_dataset, plot_z_score_distribution, normalize_z_score_prediction


#########################################################
# fitting model for single feature
#########################################################

# load data 
def load_data():
    data = np.loadtxt('data/ex1data2.txt', delimiter=',')
    # for single feature
    x_train = data[:, 0:1]
    y_train = data[:, 2]
    y_train = y_train.reshape(-1, 1)
    return x_train, y_train 

# feature engineering
x_train, y_train = load_data()
feature_names = ['x1']
plot_feature_distributions(x_train, y_train, feature_names)

# fitting 
initial_b = 0
initial_w = np.zeros(x_train.shape[1])

########################################################
# without normalization 
########################################################
w, b, cost_history, w_his, b_his = gradient_descent(x_train, y_train, initial_w, initial_b, 1e-7, 15000)
plot_cost_history(cost_history)
# for alpha = 1e-7, iters=15000
# Cost [2.39772873e+09], w [165.37699677], b [14.37058795]

# plot prediction
plot_line_1D(x_train, y_train, w, b)

# prediction
y_hat1 = np.dot(3250, w) + b
print(y_hat1)
# 537489.61007948


######################################################
# with normalization 
######################################################
# feature engineering 
x_norm, mean, std = z_score_normalize_dataset(x_train)
plot_z_score_distribution(x_norm, y_train, feature_names)

# fitting param 
w, b, cost_history, w_his, b_his = gradient_descent(x_norm, y_train, initial_w, initial_b, 1e-2, 3000)
plot_cost_history(cost_history)
# for alpha = 1e-2, iters= 3000
# Cost [2.05813274e+09], w [105764.13349281], b [340412.65957444]

# plot prediction
plot_line_1D(x_norm, y_train, w, b)

# prediction
x = normalize_z_score_prediction(3250, mean, std)
y_hat2 = np.dot(x, w) + b
#print(y_hat2)
# 508477.67753947

#########################################################
# for all features 
#########################################################
# load data
def load_data():
    data = np.loadtxt('data/ex1data2.txt', delimiter=',')
    x_train = data[:, 0:2]
    y_train = data[:, 2]
    y_train = y_train.reshape(-1, 1)
    return x_train, y_train 
x_train, y_train = load_data()

# feature engineering
feature_names = ['x1', 'x2']
plot_feature_distributions(x_train, y_train, feature_names)

########################################################
# without normalization 
########################################################
# fitting parms
w_in = np.zeros(x_train.shape[1])
b_in = 0
w, b, cost_history, w_hist, b_hist = gradient_descent(x_train, y_train, w_in, b_in, 1e-7, 10000)
plot_cost_history(cost_history)
# for alpha = 1e-7, iters = 10000
# Cost [2.39749512e+09], w [165.35476462  16.82571588], b [9.60217488]

# prediction 
x_test = np.array([3250, 3])
y_hat1 = np.dot(w, x_test) + b
print(y_hat1)
# 537463.06432757



########################################################
# with normalization 
########################################################
# normalization
x_norm, mean, std = z_score_normalize_dataset(x_train)
plot_z_score_distribution(x_norm, y_train, feature_names)

# fitting parms
w_in = np.zeros(x_norm.shape[1])
b_in = 0
w, b, cost_history, w_hist, b_hist = gradient_descent(x_norm, y_train, w_in, b_in, 1.25, 1000)
plot_cost_history(cost_history)
# for alpha = 1.25, iters= 1000
# Cost [2.04328005e+09], w [109447.79646964  -6578.35485416], b [340412.65957447]

# prediction 
x_test = np.array([3250, 3])
x_test = normalize_z_score_prediction(x_test, mean, std)
y_hat2 = np.dot(w, x_test) + b
print(y_hat2)
# 515818.5427631

# plot single feature prediction
plot_line_1D(x_norm[:, 0], y_train, w[0], b)
plot_line_1D(x_norm[:, 1], y_train, w[1], b)