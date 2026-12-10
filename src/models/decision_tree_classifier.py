import pandas as pd
from sklearn.tree import DecisionTreeClassifier

def train_decision_tree_classifier(X_train: pd.DataFrame, y_train: pd.Series, hyperparameters):
  '''Construct a decision tree classifier using specified hyperparameters'''
  model = DecisionTreeClassifier(**hyperparameters)
  model.fit(X_train, y_train)
  return model
