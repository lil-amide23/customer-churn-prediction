# customer-churn-prediction
This is my repository of baseline, KNN, and Decision Tree models to predict customer churn.

## Statement of Purpose
This repository is meant to demonstrate how a K-Nearest Neighbors (KNN) and Decision Tree classifier compare against a simple baseline classifier designed to predict whether a customer will churn (cancel their subscription) or not.

The pipeline wrangles, cleans, imputes, scales, and splits the raw data to be used by the classifiers.

## Repository Structure
~~~
.
├── main.py                
├── requirements.txt        # Python dependencies
├── README.md               # Statement of purpose and instructions
├── data/
│   ├── processed/          # Created after running the pipeline
|   │   ├── customer_churn_clean.csv
|   |   ├── customer_churn_clean_encoded_imputed_train.csv
|   |   ├── customer_churn_clean_encoded_imputed_validation.csv
|   |   ├── customer_churn_clean_encoded_imputed_test.csv
|   |   ├── knn_scaled_imputed_clean_encoded_trainX.csv
|   |   ├── knn_scaled_imputed_clean_encoded_validationX.csv
|   |   ├── knn_scaled_imputed_clean_encoded_testX.csv
|   |   ├── customer_churn_clean_encoded.csv
|   |   ├── knn_customer_churn_clean_encoded_scaled_train.csv
|   |   ├── knn_customer_churn_clean_encoded_scaled_validation.csv
|   |   ├── knn_customer_churn_clean_encoded_scaled_test.csv
|   |   ├── customer_churn_clean_encoded_train.csv
|   |   ├── customer_churn_clean_encoded_validation.csv
|   |   └── customer_churn_clean_encoded_test.csv
|   └── raw/
│       └── customer_churn_raw.csv
├── notebooks/
│   ├── Baseline Classifier.ipynb
|   ├── Decision Tree.ipynb
|   └── KNN.ipynb
└── src/
    ├── data_handling/
    │   ├── cleaning.py
    │   ├── imputing.py
    │   ├── one_hot_encoding.py
    │   ├── scaling.py
    │   └── splitting_data.py
    ├── models/
    │   ├── baseline.py
    │   ├── decision_tree_classifier.py
    │   └── knn_model.py
    └── visualization/
        ├── confusion_matrices.py
        ├── performance_comparison.py
        └── roc.py
~~~

## Dependencies
``pandas==2.2.3``
``numpy==1.26.4``
``scikit-learn==1.5.2``
``matplotlib==3.9.2``
``seaborn==0.13.2``

## Getting Started
Clone the repository and create a virtual environment with the required versions of python, pandas, etc. in `requirements.txt`. Run `python main.py` to run the pipeline.
