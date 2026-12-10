import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def plot_confusion_matrices(y_validation, y_pred_decision_tree):
    #Plot confusion matrices for all 3 models
    confusion_decision_tree = confusion_matrix(y_validation, y_pred_decision_tree)

    fig, axes = plt.subplots(1, 1, figsize=(10, 4))
    sns.heatmap(confusion_decision_tree, annot=True, fmt='d', cmap='Blues')
    axes.set_title("Decision Tree")
    plt.tight_layout()
    plt.show()

# if __name__ == "__main__":
#     # from src.data.load_data import load_dataset
#     # from src.data.preprocess import clean_dataset
#     # from src.models.train_model import train_models

#     raw = load_dataset("data/raw/card_transdata.csv")
#     clean = clean_dataset(raw)
#     y_test, baseline, knn = train_models(clean)
#     plot_confusion_matrices(y_test, baseline, knn)
#     plot_performance_comparison(y_test, baseline, knn)
