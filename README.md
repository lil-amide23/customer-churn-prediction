# customer-churn-prediction
This is my repository of basic, KNN, and a Decision Tree model to predict customer churn.

## Statement of Purpose

## Structure
~~~
.
├── main.py                 # Entry point that runs the entire pipeline
├── requirements.txt        # Python dependencies
├── data/
│   ├── processed/          # Created after running the pipeline
│   └── raw/
│       └── card_transdata.csv
├── notebooks/
│   └── [name].ipynb
└── src/
    ├── data/
    │   ├── load_data.py
    │   ├── preprocess.py
    │   └── split_data.py
    ├── features/
    │   └── build_features.py
    ├── models/
    │   ├── train_model.py
    │   ├── basic_model.py
    │   └── knn_model.py
    |   └── decision_tree_model.py
    ├── utils/
    │   └── helper_functions.py
    └── visualization/
        ├── eda.py
        └── performance.py
~~~

## Getting Started
