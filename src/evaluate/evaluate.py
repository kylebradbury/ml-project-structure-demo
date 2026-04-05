from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, precision_recall_curve, average_precision_score
from src.common import tools
import numpy as np

class Results:
    # A results class which calculates the predictions and metrics from a model
    # evaluation process
    def __init__(self,y_true,y_pred,classes, y_pred_proba=None, early_stopping_info=None) -> None:
        self.y_true = y_true
        self.y_pred = y_pred
        self.classes = classes
        self.y_pred_proba = y_pred_proba
        self.early_stopping_info = early_stopping_info
        self.metrics = {}
    
    def get_metrics(self):
        self.metrics['confusion_matrix'] = confusion_matrix(self.y_true,self.y_pred)
        self.metrics["accuracy"] = accuracy_score(self.y_true,self.y_pred)
        self.metrics["f1_score"] = f1_score(self.y_true,self.y_pred, average='weighted')
        
        # Calculate precision and recall
        from sklearn.metrics import precision_score, recall_score
        self.metrics["precision"] = precision_score(self.y_true, self.y_pred, average='weighted')
        self.metrics["recall"] = recall_score(self.y_true, self.y_pred, average='weighted')
        
        # Calculate ROC-AUC if probabilities are available
        if self.y_pred_proba is not None:
            # For multi-class classification
            if len(self.classes) > 2:
                self.metrics["roc_auc"] = roc_auc_score(self.y_true, self.y_pred_proba, multi_class='ovr', average='weighted')
                self.metrics["average_precision"] = average_precision_score(self.y_true, self.y_pred_proba, average='weighted')
                # Calculate precision-recall curve for multi-class
                self.metrics["precision_recall_curve"] = {}
                for i, class_name in enumerate(self.classes):
                    precision, recall, _ = precision_recall_curve(self.y_true == i, self.y_pred_proba[:, i])
                    self.metrics["precision_recall_curve"][class_name] = {
                        "precision": precision.tolist(),
                        "recall": recall.tolist()
                    }
            else:
                self.metrics["roc_auc"] = roc_auc_score(self.y_true, self.y_pred_proba[:, 1])
                self.metrics["average_precision"] = average_precision_score(self.y_true, self.y_pred_proba[:, 1])
                # Calculate precision-recall curve for binary classification
                precision, recall, _ = precision_recall_curve(self.y_true, self.y_pred_proba[:, 1])
                self.metrics["precision_recall_curve"] = {
                    "precision": precision.tolist(),
                    "recall": recall.tolist()
                }
        
        # Add early stopping information if available
        if self.early_stopping_info is not None:
            self.metrics["early_stopping"] = self.early_stopping_info

    def print_metrics(self):
        for key in self.metrics:
            print(f"{key} =\n {self.metrics[key]}")
        
if __name__ == "__main__":
    config = tools.load_config()
    
    # Load results
    resultspath = config["resultsrawpath"]
    Results = tools.pickle_load(resultspath)
    
    # Calculate metrics
    Results.get_metrics()
    Results.print_metrics()
    
    # Save metrics
    validationpath = config["resultsevaluatedpath"]
    tools.pickle_dump(validationpath, Results)
    