from sklearn.preprocessing import RobustScaler
import os
import pandas as pd

def scale_for_knn(X_train, X_validation, X_test):
  scaler = RobustScaler()
  scaled_X_train = scaler.fit_transform(X_train)
  scaled_X_validation = scaler.transform(X_validation)
  scaled_X_test = scaler.transform(X_test)

  return scaled_X_train, scaled_X_validation, scaled_X_test


if __name__ == "__main__":
    # Load split datasets
    cleaned_encoded_train = pd.read_csv("data/processed/customer_churn_clean_encoded_train.csv")
    cleaned_encoded_validation = pd.read_csv("data/processed/customer_churn_clean_encoded_validation.csv")
    cleaned_encoded_test = pd.read_csv("data/processed/customer_churn_clean_encoded_test.csv")
  
    # Impute using above function
    knn_scaled_imputed_clean_encoded_trainX, knn_scaled_imputed_clean_encoded_validationX, knn_scaled_imputed_clean_encoded_testX = scale_for_knn(cleaned_encoded_train, cleaned_encoded_validation, cleaned_encoded_test)
  
    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)

    # Save to processed folder
    cleaned_encoded_train.to_csv("data/processed/knn_customer_churn_clean_encoded_scaled_imputed_train.csv", index=False)
    cleaned_encoded_validation.to_csv("data/processed/knn_customer_churn_clean_encoded_scaled_imputed_validation.csv", index=False)
    cleaned_encoded_test.to_csv("data/processed/knn_customer_churn_clean_encoded_scaled_imputed_test.csv", index=False)
  
    print("All scaled KNN datasets saved to processed folder.")
