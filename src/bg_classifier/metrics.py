from __future__ import annotations
from typing import Dict, Any
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix


def classification_metrics(y_true, y_pred) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average='macro'))
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=None, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'per_class': {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'f1': f1.tolist(),
            'support': support.tolist(),
        },
        'confusion_matrix': cm,
    }
