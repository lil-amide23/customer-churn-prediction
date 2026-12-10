from src.data_handling.cleaning import clean_dataset
from src.data_handling.imputing import impute_datasets
from src.data_handling.one_hot_encoding import one_hot_encode
from src.data_handling.splitting_data import split_dataset
from src.data_handling.scaling import scale_for_knn
from src.models.baseline import predict_validation
from src.models.decision_tree_classifier import train_decision_tree_classifier
from src.models.knn import train_knn_classifier
from src.visualization.eda import do_eda
from src.visualization.best_model import plot_confusion_matrix
from src.visualization.confusion_matrices import plot_confusion_matrices
from src.visualization.performance_comparison import get_performance_comparison
from src.visualization.roc import plot_roc_curve

from sklearn.metrics import confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def main():
  features_desired = ['Age', 'Gender', 'Tenure', 'Usage Frequency', 'Support Calls', 'Payment Delay', 'Subscription Type', 'Contract Length', 'Total Spend', 'Churn']
  random_seed = 2005
  decision_tree_hyperparameters = {
    "criterion": "gini",
    "max_depth": 7,
    "max_features": 8,
    "max_leaf_nodes": 25,
    "min_samples_leaf": 2,
    "min_samples_split": 2,
    "random_state": 2005
  }
  n_neighbors = 13
  
  print("---Loading data...")
  raw_data = pd.read_csv("data/raw/customer_churn_raw.csv")

  # Print shape of the raw dataset
  print("Raw dataset shape: " + str(raw_data.shape))

  print("---Cleaning data...")
  clean_df = clean_dataset(raw_data, features_desired)

  # Print shape of the clean dataset
  print("Clean dataset shape: " + str(clean_df.shape))

  print("")
  print("---Doing EDA...")
  
  do_eda(clean_df)
  print("")
  
  print("---One-hot encoding data...")
  encoded_clean_df = one_hot_encode(clean_df)

  print("---Creating train/validate/test datasets...")
  X_train, X_validation, X_test, y_train, y_validation, y_test = split_dataset(encoded_clean_df, 0.70, 0.15, 0.15, random_seed)
  
  print("---Copying and scaling datasets for KNN model...")
  knn_X_train = X_train
  knn_X_validation = X_validation
  knn_X_test = X_test
  scaled_knn_X_train, scaled_knn_X_validation, scaled_knn_X_test = scale_for_knn(knn_X_train, knn_X_validation, knn_X_test)
  
  print("---Imputing train/validate/test datasets...")
  imputed_clean_encoded_trainX, imputed_clean_encoded_validationX, imputed_clean_encoded_testX = impute_datasets(X_train, X_validation, X_test, random_seed)
  knn_scaled_imputed_clean_encoded_trainX, knn_scaled_imputed_clean_encoded_validationX, knn_scaled_imputed_clean_encoded_testX = impute_datasets(scaled_knn_X_train, scaled_knn_X_validation, scaled_knn_X_test, random_seed)
  
  print("---Training a decision tree model...")
  decision_tree_classifier = train_decision_tree_classifier(imputed_clean_encoded_trainX, y_train, decision_tree_hyperparameters)

  print("---Training a KNN model (K = 13)...")
  knn_classifier = train_knn_classifier(knn_scaled_imputed_clean_encoded_trainX, y_train, n_neighbors)
  
  print("---Evaluating on validation sets for all models...")
  y_validation_prediction_decision_tree = decision_tree_classifier.predict(imputed_clean_encoded_validationX)
  y_validation_prediction_knn = knn_classifier.predict(knn_scaled_imputed_clean_encoded_validationX)

  # Predict using bad model
  y_validation_prediction_basline = predict_validation(X_validation)

  #predict on the other 2 models
  y_validation_probability_decision_tree = decision_tree_classifier.predict_proba(imputed_clean_encoded_validationX)[:, 1]
  y_validation_probability_knn = knn_classifier.predict_proba(knn_scaled_imputed_clean_encoded_validationX)[:, 1]

  print("---Creating confusion matrices...")
  plot_confusion_matrices(y_validation, y_validation_prediction_decision_tree, y_validation_prediction_knn, y_validation_prediction_basline)

  print("---Evaluating performance comparison...")
  get_performance_comparison(y_validation, y_validation_prediction_decision_tree, y_validation_prediction_knn, y_validation_prediction_basline)

  print("---Calculating ROC-AUC scores...")
  decision_tree_roc_auc = roc_auc_score(y_validation, y_validation_probability_decision_tree)
  knn_roc_auc = roc_auc_score(y_validation, y_validation_probability_knn)
  baseline_roc_auc = roc_auc_score(y_validation, y_validation_prediction_basline)
  
  print("ROC-AUC KNN: " + str(baseline_roc_auc))
  print("ROC-AUC KNN: " + str(knn_roc_auc))
  print("ROC-AUC Decision Tree: " + str(decision_tree_roc_auc))
  
  print("---Plotting ROC curves...")
  plot_roc_curve(y_validation, y_validation_probability_decision_tree, y_validation_probability_knn, y_validation_prediction_basline)

  # Find the best model and then predict the target variable on the test set
  best_model = decision_tree_classifier
  best_model_label = "Decision Tree"
  if decision_tree_roc_auc < knn_roc_auc:
    best_model = knn_classifier
    best_model_label = "13-KNN"

  y_test_prediction = best_model.predict(X_test)
  y_test_probability = best_model.predict_proba(X_test)[:, 1]
  plot_confusion_matrix(y_test, y_test_prediction, best_model_label)
  
  print("")
  print("Complete.")
if __name__ == "__main__":
    main()
