# from src.model import model
from src.evaluate import evaluate
import src.common.tools as tools
import src.data.dataio as dataio

def predict(config):
    # Load the data to make predictions on
    filepath = config["dataprocesseddirectory"] + "test.csv"
    [X, y] = dataio.load(filepath)
    
    # Load the model
    modelpath = config["modelpath"]
    Model = tools.pickle_load(modelpath)
    
    # Make predictions from the trained model
    [y_hat, classes] = Model.predict(X)
    [y_hat_proba, _] = Model.predict_proba(X)
    
    # Get early stopping information if available
    early_stopping_info = getattr(Model, 'early_stopping_info', None)
    
    # Save results to a convenient data structure
    Result = evaluate.Results(y, y_hat, classes, y_hat_proba, early_stopping_info)
    resultspath = config["resultsrawpath"]
    tools.pickle_dump(resultspath, Result)

if __name__ == "__main__":
    config = tools.load_config()
    predict(config)