from sklearn.impute import KNNImputer
import os
import pandas as pd

def impute_datasets(clean_encoded_trainX, clean_encoded_validationX, clean_encoded_testX, random_seed):
  '''Impute missing values using KNN (K = 6), fitted on a sample of 2000 rows of the clean, encoded dataset'''
  imputer = KNNImputer(n_neighbors = 6)

  # learn on a sample of the training data (too expensive for the whole thing :( )
  imputer.fit(clean_encoded_trainX.sample(n = 2000, random_state=random_seed))
              
  # impute on clean_encoded_trainX
  imputed_clean_encoded_trainX = imputer.transform(clean_encoded_trainX)
  
  # impute on clean_encoded_validationX
  imputed_clean_encoded_validationX = imputer.transform(clean_encoded_validationX)

  # impute on clean_encoded_testX
  imputed_clean_encoded_testX = imputer.transform(clean_encoded_testX)

  return imputed_clean_encoded_trainX, imputed_clean_encoded_validationX, imputed_clean_encoded_testX

if __name__ == "__main__":
    # Load split datasets
    cleaned_encoded_train = pd.read_csv("data/processed/customer_churn_clean_encoded_train.csv")
    cleaned_encoded_validation = pd.read_csv("data/processed/customer_churn_clean_encoded_validation.csv")
    cleaned_encoded_test = pd.read_csv("data/processed/customer_churn_clean_encoded_test.csv")

    # Load scaled datasets for KNN
    knn_cleaned_encoded_train = pd.read_csv("data/processed/knn_customer_churn_clean_encoded_scaled_train.csv")
    knn_cleaned_encoded_validation = pd.read_csv("data/processed/knn_customer_churn_clean_encoded_scaled_validation.csv")
    knn_cleaned_encoded_test = pd.read_csv("data/processed/knn_customer_churn_clean_encoded_scaled_test.csv")
    
  # Impute using above function
    imputed_clean_encoded_trainX, imputed_clean_encoded_validationX, imputed_clean_encoded_testX = impute_datasets(cleaned_encoded_train, cleaned_encoded_validation, cleaned_encoded_test)
    knn_imputed_clean_encoded_trainX, knn_imputed_clean_encoded_validationX, knn_imputed_clean_encoded_testX = impute_datasets(knn_cleaned_encoded_train, knn_cleaned_encoded_validation, knn_cleaned_encoded_test)

    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)

    # Save to processed folder
    cleaned_encoded_train.to_csv("data/processed/customer_churn_clean_encoded_imputed_train.csv", index=False)
    cleaned_encoded_validation.to_csv("data/processed/customer_churn_clean_encoded_imputed_validation.csv", index=False)
    cleaned_encoded_test.to_csv("data/processed/customer_churn_clean_encoded_imputed_test.csv", index=False)

    knn_cleaned_encoded_train.to_csv("data/processed/knn_scaled_imputed_clean_encoded_trainX.csv", index=False)
    knn_cleaned_encoded_validation.to_csv("data/processed/knn_scaled_imputed_clean_encoded_validationX.csv", index=False)
    knn_cleaned_encoded_test.to_csv("data/processed/knn_scaled_imputed_clean_encoded_testX.csv", index=False)
  
    print("All imputed datasets saved to processed folder.")
