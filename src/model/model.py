from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import numpy as np

class Model:
    # This class provides an interface for the model (while this is not
    # strictly needed for a Random Forest classifier, it shows an example
    # of how the class could be constructed if the model is bespoke)
    def __init__(self) -> None:
        self.model = []
        self.initialize()
    
    def initialize(self):
        self.model = RandomForestClassifier()
    
    def train(self,X,y, early_stopping_rounds=10, cv=5):
        # Early stopping implementation using cross-validation
        best_score = -np.inf
        patience = 0
        best_n_estimators = 10
        
        # Start with a small number of estimators and incrementally add more
        for n_estimators in range(10, 201, 10):
            self.model.set_params(n_estimators=n_estimators)
            scores = cross_val_score(self.model, X, y, cv=cv)
            mean_score = np.mean(scores)
            
            if mean_score > best_score:
                best_score = mean_score
                best_n_estimators = n_estimators
                patience = 0
            else:
                patience += 1
                
            if patience >= early_stopping_rounds:
                break
        
        # Train the model with the best number of estimators
        self.model.set_params(n_estimators=best_n_estimators)
        self.model.fit(X,y)
        
        # Return early stopping information
        return {
            "best_n_estimators": best_n_estimators,
            "best_score": best_score,
            "stopped_at": n_estimators,
            "patience_used": patience
        }
        
    def predict_proba(self,X):
        prediction = self.model.predict_proba(X)
        classes = self.model.classes_
        return [prediction, classes]

    def predict(self,X):
        prediction = self.model.predict(X)
        classes = self.model.classes_
        return [prediction, classes]