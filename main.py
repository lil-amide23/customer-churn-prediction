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
  print("---Loading data...")
  raw_data = pd.read_csv("data/raw/customer_churn_raw.csv")

  # Print shape of the raw dataset
  print("Raw dataset shape: " + str(raw_data.shape))


if __name__ == "__main__":
    main()
