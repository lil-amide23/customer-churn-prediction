import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def plot_confusion_matrix(y_validation, y_pred, label):
    '''Plot a confusion matrix'''
    cm = confusion_matrix(y_validation, y_pred)

    plt.figure()
    
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Best Model (" + label + ") Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()
