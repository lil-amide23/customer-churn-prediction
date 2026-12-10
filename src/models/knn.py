import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

# Construct a decision tree classifier using specified hyperparameters
def train_knn_classifier(X_train: pd.DataFrame, y_train: pd.Series, n_neighbors = 13):
  knn_model = KNeighborsClassifier(n_neighbors = n_neighbors)
  knn_model.fit(X_train, y_train)
  return knn_model
