import argparse
import flwr as fl
import torch
import torch.nn as nn
import model as fl_model
import dataset
import utils
import config

# Parse Client ID argument needed to partition data correctly
parser = argparse.ArgumentParser(description="Flower FL Client")
parser.add_argument("--cid", type=int, required=True, help="Client ID (e.g., 0, 1, 2)")
args = parser.parse_args()

class PneumoniaClient(fl.client.NumPyClient):
    def __init__(self, cid):
        self.cid = cid
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device set to: {self.device}")
        
        # Load specific partitioned data shard for this client
        print(f"Loading data for Client {self.cid}...")
        self.trainloader, self.testloader = dataset.load_data(self.cid)
        
        # Initialize Model
        self.net = fl_model.load_model(config.MODEL_PATH)
        
        # Setup Loss and Optimizer 
        # Only training the fully connected (fc) layer as the backbone is frozen
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.net.fc.parameters(), lr=config.LEARNING_RATE)

    def get_parameters(self, config):
        """Extract parameters to send back to the server."""
        return fl_model.get_parameters(self.net)

    def fit(self, parameters, config_dict):
        """Receive global weights from server, train locally, and return new weights."""
        fl_model.set_parameters(self.net, parameters)
        
        print(f"[Client {self.cid}] Training on local data...")
        utils.train(
            self.net, 
            self.trainloader, 
            self.optimizer, 
            self.criterion, 
            self.device, 
            config.LOCAL_EPOCHS
        )
        
        # Return updated local weights along with the number of training examples
        return fl_model.get_parameters(self.net), len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config_dict):
        """Receive global weights and evaluate them on the local test set."""
        fl_model.set_parameters(self.net, parameters)
        
        loss, accuracy = utils.test(self.net, self.testloader, self.criterion, self.device)
        print(f"[Client {self.cid}] Validation Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
        
        # Send accuracy metrics back to the server
        return float(loss), len(self.testloader.dataset), {"accuracy": float(accuracy)}

if __name__ == "__main__":
    print(f"Starting Client {args.cid}...")
    
    # Start the Flower NumPyClient
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=PneumoniaClient(args.cid),
    )
