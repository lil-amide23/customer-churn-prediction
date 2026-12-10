import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def plot_confusion_matrices(y_validation, y_pred_decision_tree, y_pred_knn, y_pred_baseline):
    '''Plot confusion matrices for all 3 models'''
    confusion_decision_tree = confusion_matrix(y_validation, y_pred_decision_tree)
    confusion_knn = confusion_matrix(y_validation, y_pred_knn)
    confusion_baseline = confusion_matrix(y_validation, y_pred_baseline)

    fig, axes = plt.subplots(1, 3, figsize=(14, 6))

    sns.heatmap(confusion_decision_tree, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title("Decision Tree")
    
    sns.heatmap(confusion_knn, annot=True, fmt='d', cmap='Blues', ax=axes[1])
    axes[1].set_title('13-NN')

    sns.heatmap(confusion_baseline, annot=True, fmt='d', cmap='Blues', ax=axes[2])
    axes[2].set_title('Baseline Classifier')

    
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
