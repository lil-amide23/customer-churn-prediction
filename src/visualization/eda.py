import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def do_eda(cleaned_data: pd.DataFrame) -> None:
  '''Perform EDA on the cleaned data'''
  numeric_train = cleaned_data.select_dtypes(include=np.number)
  for numeric_column in numeric_train.columns.tolist():
    if(abs(numeric_train[numeric_column].corr(numeric_train["Churn"])) > 0.2):
        print(numeric_column + " correlation to Churn: " + str(numeric_train[numeric_column].corr(numeric_train["Churn"])) + " [high]")
        
    else: print(numeric_column + " correlation to Churn: " + str(numeric_train[numeric_column].corr(numeric_train["Churn"])))

if __name__ == "__main__":
    clean = pd.read_csv("data/processed/customer_churn_clean.csv")
    do_eda(clean)
