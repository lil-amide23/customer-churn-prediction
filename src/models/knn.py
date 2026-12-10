import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

def train_knn_classifier(X_train: pd.DataFrame, y_train: pd.Series, n_neighbors = 13):
  '''Construct a knn classifier using specified hyperparameters'''
  knn_model = KNeighborsClassifier(n_neighbors = n_neighbors)
  knn_model.fit(X_train, y_train)
  return knn_model
