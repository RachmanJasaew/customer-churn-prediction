from sklearn.metrics import (
    confusion_matrix,
    recall_score,
    roc_auc_score,
    roc_curve
)

def evaluate_model(model, X, y):
    y_pred = model.predict(X)
    y_scores = model.predict_proba(X)[:, 1]

    return {
        "recall": recall_score(y, y_pred),
        "auc": roc_auc_score(y, y_scores),
        "confusion_matrix": confusion_matrix(y, y_pred),
        "roc_curve": roc_curve(y, y_scores)
    }
