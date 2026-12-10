import os
import pandas as pd

def one_hot_encode(data: pd.DataFrame):
  '''Perform one-hot encoding on the dataframe to end up with no non-numeric columns'''
  train = data

  # one-hot endode subscriptions and contracts
  if ("Subscription Type" in train.columns.tolist()) and ("Contract Length" in train.columns.tolist()):
      encoded_train = pd.get_dummies(
          train,
          columns=["Subscription Type", "Contract Length"],
          drop_first=True
      )
  
      # make true 1 and false 0
      encoded_train["Subscription Type_Premium"] = encoded_train.loc[:, "Subscription Type_Premium"].apply(lambda x: 1 if x == True else 0)
      encoded_train["Subscription Type_Standard"] = encoded_train.loc[:, "Subscription Type_Standard"].apply(lambda x: 1 if x == True else 0)
      encoded_train["Contract Length_Monthly"] = encoded_train.loc[:, "Contract Length_Monthly"].apply(lambda x: 1 if x == True else 0)
      encoded_train["Contract Length_Quarterly"] = encoded_train.loc[:, "Contract Length_Quarterly"].apply(lambda x: 1 if x == True else 0)
      print("using subscription and contract columns")
      
  elif "Subscription Type" in train.columns.tolist():
      encoded_train = pd.get_dummies(
          train,
          columns=["Subscription Type"],
          drop_first=True
      )
  
      # make true 1 and false 0
      encoded_train["Subscription Type_Premium"] = encoded_train.loc[:, "Subscription Type_Premium"].apply(lambda x: 1 if x == True else 0)
      encoded_train["Subscription Type_Standard"] = encoded_train.loc[:, "Subscription Type_Standard"].apply(lambda x: 1 if x == True else 0)
      print("using subscription columns")
  
  elif "Contract Length" in train.columns.tolist():
      encoded_train = pd.get_dummies(
          train,
          columns=["Contract Length"],
          drop_first=True
      )
  
      # make true 1 and false 0
      encoded_train["Contract Length_Monthly"] = encoded_train.loc[:, "Contract Length_Monthly"].apply(lambda x: 1 if x == True else 0)
      encoded_train["Contract Length_Quarterly"] = encoded_train.loc[:, "Contract Length_Quarterly"].apply(lambda x: 1 if x == True else 0)
      print("using contract columns")
  
  else: encoded_train = train
  
  return encoded_train


if __name__ == "__main__":
    # Load already cleaned data
    cleaned_data = pd.read_csv("data/processed/customer_churn_clean.csv")
  
    # Encode using above function
    encoded_data = one_hot_encode(cleaned_data)
  
    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)
  
    # Save to processed folder
    delivery_path = "data/processed/customer_churn_clean_encoded.csv"
    encoded_data.to_csv(delivery_path, index=False)
    print(f"Encoded data saved to {delivery_path}")
