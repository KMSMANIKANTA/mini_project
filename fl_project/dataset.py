import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import config

def load_data(cid: int):
    """Load, partition and return dataloaders for specific client ID."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_dir = os.path.join(config.DATASET_PATH, "train")
    test_dir = os.path.join(config.DATASET_PATH, "test")
    
    # Load dataset using standard PyTorch ImageFolder
    print(f"Loading dataset from {train_dir}...")
    full_train_dataset = datasets.ImageFolder(train_dir, transform=transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=transform)
    
    # Partition dataset into evenly sized chunks for the clients
    partition_size = len(full_train_dataset) // config.NUM_CLIENTS
    lengths = [partition_size] * config.NUM_CLIENTS
    
    # Handle remainder for the last client
    lengths[-1] += len(full_train_dataset) - sum(lengths)
    
    # Set seed for reproducible splits across all clients
    generator = torch.Generator().manual_seed(42)
    partitions = random_split(full_train_dataset, lengths, generator=generator)
    
    # Get the specific data shard for this client
    client_dataset = partitions[cid]
    
    # Create dataloaders
    trainloader = DataLoader(client_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    print(f"Client {cid} dataset loaded: {len(client_dataset)} training images.")
    
    return trainloader, testloader
