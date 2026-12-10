from sklearn.preprocessing import RobustScaler
import os
import pandas as pd

def scale_for_knn(X_train, X_validation, X_test):
  scaler = RobustScaler()
  scaled_X_train = scaler.fit_transform(X_train)
  scaled_X_validation = scaler.transform(X_validation)
  scaled_X_test = scaler.transform(X_test)

  return scaled_X_train, scaled_X_validation, scaled_X_test
