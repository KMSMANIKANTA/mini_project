# Pneumonia Detection & Federated Learning System

This project implements a privacy-preserving pneumonia detection system using Federated Learning. It includes a training pipeline, a Flask-based aggregation dashboard, and an in-browser private prediction tool.

## Project Structure

- `project/`: Flask Web Application (Dashboard, Aggregation, and Predict).
  - `project/models/`: Stores the global PyTorch model (`.pth`).
  - `project/static/model/`: Stores the ONNX model for browser-side inference.
- `fl_project/`: Federated Learning simulation environment (Client/Server logic).
- `pneumonia-mini.ipynb`: The training notebook where the project started.

## Setup Instructions

### 1. Environment Setup
It is recommended to use a virtual environment:
```bash
python -m venv venv
source venv/Scripts/activate  # Windows
# or
source venv/bin/activate      # Linux/macOS
```

Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Running the Dashboard (Flask)
The dashboard allows you to aggregate client weights and visualize the global model status.
```bash
cd project
python app.py
```
Visit `http://127.0.0.1:5000` in your browser.

### 3. Running the Federated Learning Simulation
To simulate a federated learning round with multiple clients:
```bash
cd fl_project
# If on Windows:
./run_simulation.ps1
# Otherwise, run the server and clients manually:
# python server.py
# python client.py --cid 0
# python client.py --cid 1
```

## Privacy & Security
- **Predict Page**: All image analysis happens locally in your browser using **ONNX Runtime Web**. No image data is ever sent to the server.
- **Federated Training**: Only model weights (gradients) are shared with the server; raw patient data never leaves the client machines.

---

## Notes for Collaborators
- The **Dataset** (`chest_xray_balanced`) is ignored in this repository due to its size. Please acquire it separately and ensure the path in `fl_project/config.py` matches your local storage.
- The **Models** (`.pth` and `.onnx`) are included in `project/` so you can start using the app immediately.
