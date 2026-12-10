import pandas as pd

def predict_validation(validationX):
  '''Predict Churn for the baseline classifier'''
  output = pd.DataFrame()
  output["predictions"] = validationX["Support Calls"].fillna(0).apply(lambda x: 1 if x > 2.0 else 0)
  return output["predictions"].tolist()
