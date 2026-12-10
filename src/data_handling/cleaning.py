import os
import pandas as pd

def clean_dataset(raw_data: pd.DataFrame, features_desired):
  '''Clean the dataset by patching up missing values and dropping unneeded columns'''
  train = raw_data
  
  # immediately fix support calls and payment delay
  train.loc[train["Support Calls"] == "none", "Support Calls"] = "0"
  train['Support Calls'] = train['Support Calls'].astype('Int64')
  train["Payment Delay"] = (((train["Last Payment Date"].str[1].astype(int) - train["Last Due Date"].str[1].astype(int))*30) + train["Last Payment Date"].str[3:].astype(int)) - train["Last Due Date"].str[3:].astype(int)
  train["Gender"] = train["Gender"].apply(lambda x: 1 if x == "Male" else 0)

  #Drop I've gotten all I need from this
  train.drop(columns=["Last Due Date"], inplace=True)
  
  #Drop the Customer ID column, customer status column
  train.drop(columns=["CustomerID"], inplace=True)
  train.drop(columns=["Customer Status"], inplace=True)
  
  train.drop(columns = list(set(train.columns.tolist()) - set(features_desired)), inplace = True)
  cleaned_data = train
  
  return cleaned_data

if __name__ == "__main__":
    # Load raw data
    raw_data = pd.read_csv("data/raw/customer_churn_raw.csv")
  
    # Clean using above function
    cleaned_data = clean_dataset(raw_data)
  
    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)
  
    # Save to processed folder
    delivery_path = "data/processed/customer_churn_clean.csv"
    cleaned_data.to_csv(delivery_path, index=False)
    print(f"Cleaned data saved to {delivery_path}")
