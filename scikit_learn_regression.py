import numpy as np
from regression_utils import plot_feature_distributions

## SGDRegressor ##

from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

## LinearRegression ##
from sklearn.linear_model import LinearRegression

def load_data():
    data = np.loadtxt('data/houses.txt', delimiter=',')
    x_train = data[:, 0:4]
    y_train = data[:, 4]    
    feature_names = ['Size (sq ft)', 'Bedrooms', 'Floors', 'Age (years)']
    return x_train, y_train, feature_names

x_train, y_train, feature_names = load_data()

# normalize data 
scaler = StandardScaler()
X_norm = scaler.fit_transform(x_train)

# normalized data vs original data
plot_feature_distributions(x_train, y_train, feature_names)
plot_feature_distributions(X_norm, y_train, feature_names)

# regression model
sgdr = SGDRegressor(max_iter=1000)
sgdr.fit(X_norm, y_train)
#print(f"number of iterations completed: {sgdr.n_iter_}, number of weight updates: {sgdr.t_}")

# parameters
b_norm = sgdr.intercept_
w_norm = sgdr.coef_
#print(f"weights after normalization: {w_norm}, bias after normalization: {b_norm}")

# prediction vs 
y_pred = sgdr.predict(X_norm)
#print(y_pred)

##################################################
# using linearRegression from sklearn
##################################################
x_train = np.array([1, 2])
y_train = np.array([300, 500])

# model 
linear_model = LinearRegression()
linear_model.fit(x_train.reshape(-1, 1), y_train)

# parameters
b = linear_model.intercept_
w = linear_model.coef_
print(f"weights: {w}, bias: {b}")

# prediction
y_pred = linear_model.predict(x_train.reshape(-1, 1))
print(y_pred)