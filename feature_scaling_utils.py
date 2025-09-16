import numpy as np
import matplotlib.pyplot as plt

# Feature Scaling dataset (for all data examples)
def z_score_normalize_dataset(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    X_norm = (X - mean) / std
    return X_norm, mean, std

# Normalize a single data point (for prediction)
def normalize_z_score_prediction(x, mean, std):
    return (x - mean) / std

# plot features after z-score normalization
def plot_z_score_distribution(x, y, feature_names):
    X_norm = z_score_normalize_dataset(x)[0]
    Y_norm = z_score_normalize_dataset(y)[0]
    plt.figure(figsize=(10, 8))
    if len(feature_names) == 1:
        plt.subplot(2, 2, 1)
        plt.scatter(X_norm, Y_norm)
        plt.xlabel(feature_names[0])
        plt.ylabel('Frequency')
        plt.title(f'Z-score Distribution of {feature_names[0]}')
    else:
        for i in range(len(feature_names)):
            plt.subplot(2, 2, i + 1)
            plt.scatter(X_norm[:, i], Y_norm)
            plt.xlabel(feature_names[i])
            plt.ylabel('Frequency')
            plt.title(f'Z-score Distribution of {feature_names[i]}')
    plt.tight_layout()
    plt.show()