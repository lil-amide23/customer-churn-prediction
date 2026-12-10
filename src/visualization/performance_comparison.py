from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def get_performance_comparison(y_validation, y_pred_decision_tree, y_pred_knn, y_pred_baseline):
    '''Make bar charts to compare all 3 models by Accuracy, Precision, Recall, and F1 score'''
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    # baseline_scores = [
    #     accuracy_score(y_test, y_pred_baseline),
    #     precision_score(y_test, y_pred_baseline, zero_division=0),
    #     recall_score(y_test, y_pred_baseline),
    #     f1_score(y_test, y_pred_baseline)
    # ]

    baseline_scores = [
        accuracy_score(y_validation, y_pred_baseline),
        precision_score(y_validation, y_pred_baseline),
        recall_score(y_validation, y_pred_baseline),
        f1_score(y_validation, y_pred_baseline)
    ]
    
    knn_scores = [
        accuracy_score(y_validation, y_pred_knn),
        precision_score(y_validation, y_pred_knn),
        recall_score(y_validation, y_pred_knn),
        f1_score(y_validation, y_pred_knn)
    ]

    decision_tree_scores = [
        accuracy_score(y_validation, y_pred_decision_tree),
        precision_score(y_validation, y_pred_decision_tree),
        recall_score(y_validation, y_pred_decision_tree),
        f1_score(y_validation, y_pred_decision_tree)
    ]
  
    summary = pd.DataFrame({'Metric': metrics, 'Baseline': baseline_scores, 'KNN': knn_scores, 'Decision Tree': decision_tree_scores})
    summary.plot(x='Metric', kind='bar', figsize=(14, 7))
    plt.ylim(0, 1)
    plt.title('Model Performance Comparison')
    plt.tight_layout()
    plt.show()
