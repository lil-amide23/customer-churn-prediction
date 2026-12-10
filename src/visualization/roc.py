import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

def plot_roc_curve(y_validation, y_probability_decision_tree, y_probability_knn, y_prediction_baseline):
  '''Make a ROC curve and also output the ROC-AUC score for the 3 models'''
  fpr_decision_tree, tpr_decision_tree, _ = roc_curve(y_validation, y_probability_decision_tree)
  auc_decision_tree = roc_auc_score(y_validation, y_probability_decision_tree)

  fpr_knn, tpr_knn, _ = roc_curve(y_validation, y_probability_knn)
  auc_knn = roc_auc_score(y_validation, y_probability_knn)
  
  fpr_baseline, tpr_baseline, _ = roc_curve(y_validation, y_prediction_baseline)
  auc_baseline = roc_auc_score(y_validation, y_prediction_baseline)

  fig, axes = plt.subplots(1, 3, figsize=(15, 7))

  axes[0].plot(fpr_decision_tree, tpr_decision_tree, label=f"AUC = {auc_decision_tree:.3f}")
  axes[0].plot([0, 1], [0, 1], "--", color="gray")
  axes[0].set_xlabel("False Positive Rate")
  axes[0].set_ylabel("True Positive Rate")
  axes[0].set_title(f"ROC Curve - Decision Tree (AUC={auc_decision_tree:.3f})")
  axes[0].legend()

  axes[1].plot(fpr_knn, tpr_knn, label=f"AUC = {auc_knn:.3f}")
  axes[1].plot([0, 1], [0, 1], "--", color="gray")
  axes[1].set_xlabel("False Positive Rate")
  axes[1].set_ylabel("True Positive Rate")
  axes[1].set_title(f"ROC Curve - KNN (K = 13, AUC={auc_knn:.3f})")
  axes[1].legend()

  axes[2].plot(fpr_baseline, tpr_baseline, label=f"AUC = {auc_baseline:.3f}")
  axes[2].plot([0, 1], [0, 1], "--", color="gray")
  axes[2].set_xlabel("False Positive Rate")
  axes[2].set_ylabel("True Positive Rate")
  axes[2].set_title(f"ROC Curve - Baseline (AUC={auc_baseline:.3f})")
  axes[2].legend()
  
  plt.tight_layout()
  plt.show()

  # fpr, tpr, _ = roc_curve(y_validation, y_probability_decision_tree)
  # auc = roc_auc_score(y_validation, y_probability_decision_tree)
  # plt.figure()
  # plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
  # plt.plot([0, 1], [0, 1], "--", color="gray")
  # plt.xlabel("False Positive Rate")
  # plt.ylabel("True Positive Rate")
  # plt.title(f"ROC Curve - DT (AUC={auc:.3f})")
  # plt.legend()
  # plt.tight_layout()
  # plt.show()
  # # return auc
