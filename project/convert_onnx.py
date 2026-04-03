import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
from torchvision.models import resnet18

def load_fl_model(model_path):
    print("Loading PyTorch model...")
    model = resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model

def convert_to_onnx():
    try:
        model_path = "models/global_model.pth"
        model = load_fl_model(model_path)
        
        onnx_dir = "static/model"
        os.makedirs(onnx_dir, exist_ok=True)
        onnx_path = os.path.join(onnx_dir, "model.onnx")
        
        # Clean up any old broken files natively so they don't corrupt the web load
        if os.path.exists(onnx_path): os.remove(onnx_path)
        if os.path.exists(onnx_path + ".data"): os.remove(onnx_path + ".data")
        
        print(f"Exporting PyTorch to ONNX at {os.path.abspath(onnx_path)}...")
        dummy_input = torch.randn(1, 3, 224, 224)
        
        # Force a strict monolithic file.
        torch.onnx.export(
            model, 
            dummy_input, 
            onnx_path, 
            export_params=True,
            input_names=['input'], 
            output_names=['output'], 
            opset_version=14,
            do_constant_folding=True
        )
        
        print("Embedding external data into ONE monolithic file...")
        import onnx
        onnx_model = onnx.load(onnx_path)
        onnx.load_external_data_for_model(onnx_model, onnx_dir)
        
        final_path = os.path.join(onnx_dir, "model_final.onnx")
        onnx.save_model(onnx_model, final_path, save_as_external_data=False)
        
        # Cleanup
        os.remove(onnx_path)
        if os.path.exists(onnx_path + ".data"):
            os.remove(onnx_path + ".data")
        os.rename(final_path, onnx_path)
        
        print(f"Successfully converted PyTorch model to a SINGLE ONNX file at {os.path.abspath(onnx_path)}")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error during conversion: {e}")

if __name__ == "__main__":
    convert_to_onnx()
