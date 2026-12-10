import pandas as pd

def predict_validation(‎imputed_clean_encoded_validationX):
  imputed_clean_encoded_validationX
  output = pd.DataFrame()
  output["predictions"] = imputed_clean_encoded_validationX["Support Calls"].apply(lambda x: 1 if x > 2.0 else 0)
  return output["predictions"].tolist()
