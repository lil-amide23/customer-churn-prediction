import os
import pandas as pd
from sklearn.model_selection import train_test_split

def split_dataset(clean_encoded_data, train_fraction = 0.70, validation_fraction = 0.15, test_fraction = 0.15, random_seed):
  X = clean_encoded_data.drop(columns = ["Churn"])
  y = clean_encoded_data["Churn"]
  
  # Split into train and validation
  X_train, X_validation, y_train, y_validation = train_test_split(
      X, y, test_size = test_fraction, random_state = 2005, stratify = y
  )

  return 
