import flwr as fl
import config
import model as fl_model
import torch
from collections import OrderedDict

# Create a custom strategy to save the models after aggregation
class SaveModelStrategy(fl.server.strategy.FedAvg):
    def aggregate_fit(
        self,
        server_round: int,
        results: list,
        failures: list,
    ):
        # Call the parent class (FedAvg) to actually aggregate the weights
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)

        if aggregated_parameters is not None:
            print(f"Saving global model for round {server_round}...")
            
            # Convert Flower Parameters to NumPy arrays
            aggregated_ndarrays = fl.common.parameters_to_ndarrays(aggregated_parameters)

            # Reconstruct the PyTorch model
            net = fl_model.load_model()
            params_dict = zip(net.state_dict().keys(), aggregated_ndarrays)
            import os
            # Ensure the "fl_models" directory exists first
            save_dir = os.path.join(config.BASE_DIR, "fl_models")
            os.makedirs(save_dir, exist_ok=True)
            
            # Save the PyTorch model locally
            save_path = os.path.join(save_dir, f"flower_model_round_{server_round}.pth")
            torch.save(net.state_dict(), save_path)
            print(f"✅ Model saved to {save_path}")

            # If this is the final round, save a special copy named fl_final_model.pth
            if server_round == config.NUM_ROUNDS:
                final_path = os.path.join(save_dir, "fl_final_model.pth")
                torch.save(net.state_dict(), final_path)
                print(f"🌟 Final FL model ready for website at {final_path}")

        return aggregated_parameters, aggregated_metrics


def main():
    print("Starting Federated Learning Server...")
    
    # Configure our Custom Strategy
    strategy = SaveModelStrategy(
        fraction_fit=1.0,           
        fraction_evaluate=1.0,      
        min_fit_clients=config.NUM_CLIENTS,      
        min_evaluate_clients=config.NUM_CLIENTS, 
        min_available_clients=config.NUM_CLIENTS,
    )

    # Start the flower server
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=config.NUM_ROUNDS),
        strategy=strategy,
    )
    
    print("Federated Learning Completed!")

if __name__ == "__main__":
    main()
