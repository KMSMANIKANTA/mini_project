import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "chest_xray_balanced")
MODEL_PATH = os.path.join(BASE_DIR, "resnet_pneumonia.pth")

# FL Hyperparameters
NUM_CLIENTS = 3
BATCH_SIZE = 32
LEARNING_RATE = 0.001
LOCAL_EPOCHS = 2
NUM_ROUNDS = 5
