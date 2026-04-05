import os
import sys
import pickle
from src.common import tools
from src.model import train
from src.model import predict
from src.evaluate import evaluate

# Add the project root to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def test_end_to_end():
    """End-to-end test for the complete pipeline"""
    # Load configuration
    config = tools.load_config()
    
    # Step 1: Train the model
    print("Step 1: Training the model...")
    train.train(config)
    
    # Verify model was created
    assert os.path.exists(config["modelpath"]), "Model file was not created"
    
    # Step 2: Make predictions
    print("Step 2: Making predictions...")
    predict.predict(config)
    
    # Verify results file was created
    assert os.path.exists(config["resultsrawpath"]), "Results file was not created"
    
    # Step 3: Evaluate results
    print("Step 3: Evaluating results...")
    
    # Load results
    Results = tools.pickle_load(config["resultsrawpath"])
    
    # Calculate metrics
    Results.get_metrics()
    
    # Verify all required metrics are present
    required_metrics = ["accuracy", "f1_score", "precision", "recall", "roc_auc", "average_precision"]
    for metric in required_metrics:
        assert metric in Results.metrics, f"Metric {metric} is missing"
    
    # Verify metrics are within reasonable ranges
    assert 0 <= Results.metrics["accuracy"] <= 1, "Accuracy should be between 0 and 1"
    assert 0 <= Results.metrics["f1_score"] <= 1, "F1 score should be between 0 and 1"
    assert 0 <= Results.metrics["precision"] <= 1, "Precision should be between 0 and 1"
    assert 0 <= Results.metrics["recall"] <= 1, "Recall should be between 0 and 1"
    assert 0 <= Results.metrics["roc_auc"] <= 1, "ROC-AUC should be between 0 and 1"
    assert 0 <= Results.metrics["average_precision"] <= 1, "Average precision should be between 0 and 1"
    
    # Save evaluated results
    validationpath = config["resultsevaluatedpath"]
    tools.pickle_dump(validationpath, Results)
    
    # Verify evaluated results file was created
    assert os.path.exists(validationpath), "Evaluated results file was not created"
    
    print("All tests passed!")
    print("Metrics:")
    Results.print_metrics()

if __name__ == "__main__":
    test_end_to_end()