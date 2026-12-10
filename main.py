from src.data_handling.cleaning import clean_dataset
from src.data_handling.imputing import impute_datasets
from src.data_handling.one_hot_encoding import one_hot_encode
from src.data_handling.splitting_data import split_dataset

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def main():
  features_desired = ['Age', 'Gender', 'Tenure', 'Usage Frequency', 'Support Calls', 'Payment Delay', 'Subscription Type', 'Contract Length', 'Total Spend', 'Churn']
  
  print("---Loading data...")
  raw_data = pd.read_csv("data/raw/customer_churn_raw.csv")

  # Print shape of the raw dataset
  print("Raw dataset shape: " + str(raw_data.shape))

  print("---Cleaning data...")
  clean_df = clean_dataset(raw_data, features_desired)

  print("---One-hot encoding data...")
  encoded_clean_df = one_hot_encode(clean_df)
  print(encoded_clean_df.head(2))

if __name__ == "__main__":
    main()
