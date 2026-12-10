import os
import pandas as pd
from sklearn.model_selection import train_test_split

def split_dataset(clean_encoded_data, train_fraction = 0.70, validation_fraction = 0.15, test_fraction = 0.15, random_seed=2005):
  '''Split the cleaned dataset into training, validation, and test sets'''
  X = clean_encoded_data.drop(columns = ["Churn"])
  y = clean_encoded_data["Churn"]
  
  # Split into train and validation
  X_train, X_temp, y_train, y_temp = train_test_split(
      X, y, test_size = test_fraction, random_state = random_seed, stratify = y
  )

  X_validation, X_test, y_validation, y_test = train_test_split(
      X_temp, y_temp, test_size = validation_fraction, random_state = random_seed, stratify = y_temp
  )

  return X_train, X_validation, X_test, y_train, y_validation, y_test

if __name__ == "__main__":
    # Load already cleaned data
    cleaned_encoded_data = pd.read_csv("data/processed/customer_churn_clean_encoded.csv")
  
    # Encode using above function
    training, validation, testing = split_dataset(cleaned_encoded_data, 0.70, 0.15, 0.15, 2005)
  
    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)

    # Save to processed folder
    training.to_csv("data/processed/customer_churn_clean_encoded_train.csv", index=False)
    validation.to_csv("data/processed/customer_churn_clean_encoded_validation.csv", index=False)
    testing.to_csv("data/processed/customer_churn_clean_encoded_test.csv", index=False)
  
    print("All split datasets saved to processed folder.")
