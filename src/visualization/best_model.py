import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def plot_confusion_matrices(y_validation, y_pred, label):
    '''Plot a confusion matrix'''
    confusion_matrix = confusion_matrix(y_validation, y_pred)

    fig, axes = plt.subplots(1, 1, figsize=(12, 5))

    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title(label)
     
    plt.tight_layout()
    plt.show()
