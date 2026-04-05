from src.model import model
import src.common.tools as tools
import src.data.dataio as dataio

def train(config):
    # Load the data
    filepath = config["dataprocesseddirectory"] + "train.csv"
    [X, y] = dataio.load(filepath)
    
    # Get early stopping parameters from config
    early_stopping_rounds = config.get("early_stopping_rounds", 10)
    cv = config.get("cv", 5)
    
    # Train the model
    Model = model.Model()
    early_stopping_info = Model.train(X, y, early_stopping_rounds=early_stopping_rounds, cv=cv)
    
    # Add early stopping information to the model object
    Model.early_stopping_info = early_stopping_info
    
    # Save the trained model
    tools.pickle_dump(config["modelpath"], Model)

if __name__ == "__main__":
    config = tools.load_config()
    train(config)