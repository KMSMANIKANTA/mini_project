import torch
import torch.nn as nn
from torchvision.models import resnet18
from collections import OrderedDict

def load_model(pretrained_path=None):
    """Loads a ResNet18 model modified for 2 classes and optionally loads weights."""
    model = resnet18(weights=None)
    
    # Modify final layer for NORMAL vs PNEUMONIA
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    
    # Load pretrained weights if provided 
    if pretrained_path:
        try:
            # We load onto CPU first to avoid memory spikes, users device decides later
            model.load_state_dict(torch.load(pretrained_path, map_location="cpu"))
            print(f"✅ Loaded pretrained weights from {pretrained_path}")
        except Exception as e:
            print(f"⚠️ Could not load pretrained weights: {e}. Starting from scratch.")
            
    # Freeze the backbone, only train the fully connected layer
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True

    return model

def get_parameters(net):
    """Extract model parameters (weights) as a list of NumPy arrays."""
    return [val.cpu().numpy() for _, val in net.state_dict().items()]

def set_parameters(net, parameters):
    """Set model parameters (weights) from a list of NumPy arrays."""
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)
