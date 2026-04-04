import os
import json
import torch
import logging
from datetime import datetime
from flask import Flask, render_template, send_from_directory, request, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
UPLOADS_DIR = os.path.join(os.path.dirname(__file__), 'uploads')
ALLOWED_EXTENSIONS = {'pth', 'json'}

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Persistent storage files ──
LOG_FILE = os.path.join(os.path.dirname(__file__), 'activity_log.json')

def _load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception:
            return default
    return default

def _save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

# Load from disk on startup
activity_log = _load_json(LOG_FILE, [])

def add_log(message):
    ts = datetime.now().strftime('%H:%M:%S')
    entry = f'[{ts}] {message}'
    activity_log.append(entry)
    if len(activity_log) > 50:
        activity_log.pop(0)
    _save_json(LOG_FILE, activity_log)
    app.logger.info(message)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_next_client_id():
    """Assign next available client_N id based on existing files in uploads/."""
    existing = os.listdir(UPLOADS_DIR)
    ids = []
    for f in existing:
        name = f.rsplit('.', 1)[0]  # strip extension
        if name.startswith('client_'):
            try:
                ids.append(int(name.split('_', 1)[1]))
            except ValueError:
                pass
    return max(ids, default=0) + 1


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/federated')
def federated():
    return render_template('federated.html')

@app.route('/predict')
def predict():
    return render_template('predict.html')


@app.route('/download-model')
def download_model():
    model_path = os.path.join(MODELS_DIR, 'global_model.pth')
    if not os.path.exists(model_path):
        return jsonify({'error': 'Global model not found. Please run aggregation first.'}), 404
    add_log('Global model downloaded by a client.')
    return send_from_directory(MODELS_DIR, 'global_model.pth', as_attachment=True)


@app.route('/upload-weights', methods=['POST'])
def upload_weights():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request.'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': f'Invalid file type. Only .pth and .json files are allowed.'}), 400

    ext = file.filename.rsplit('.', 1)[1].lower()
    client_id = get_next_client_id()
    filename = f'client_{client_id}.{ext}'
    save_path = os.path.join(UPLOADS_DIR, filename)
    file.save(save_path)

    file_size_kb = round(os.path.getsize(save_path) / 1024, 1)

    add_log(f'Client {client_id} uploaded weights ({filename}, {file_size_kb} KB).')

    return jsonify({
        'message': 'Upload successful.',
        'client_id': client_id,
        'filename': filename,
        'size_kb': file_size_kb
    }), 200


@app.route('/list-uploads')
def list_uploads():
    files = []
    for f in sorted(os.listdir(UPLOADS_DIR)):
        path = os.path.join(UPLOADS_DIR, f)
        if os.path.isfile(path):
            files.append({
                'filename': f,
                'size_kb': round(os.path.getsize(path) / 1024, 1)
            })
    return jsonify({'uploads': files, 'count': len(files)})


@app.route('/clear-uploads', methods=['POST'])
def clear_uploads():
    """Remove all files from the uploads directory."""
    count = 0
    for f in os.listdir(UPLOADS_DIR):
        path = os.path.join(UPLOADS_DIR, f)
        if os.path.isfile(path):
            os.remove(path)
            count += 1
    add_log(f'Cleared {count} client upload(s).')
    return jsonify({'message': f'Cleared {count} file(s).', 'cleared': count})


@app.route('/logs')
def get_logs():
    """Return the activity log."""
    return jsonify({'logs': activity_log})


# Aggregation endpoint (FedAvg)
@app.route('/aggregate', methods=['POST'])
def aggregate():
    # Gather uploaded model files
    uploaded_files = [f for f in os.listdir(UPLOADS_DIR) if f.split('.')[-1].lower() in ALLOWED_EXTENSIONS]
    if not uploaded_files:
        return jsonify({'error': 'No uploaded model files found.'}), 400

    weight_dicts = []
    for fname in uploaded_files:
        path = os.path.join(UPLOADS_DIR, fname)
        ext = fname.rsplit('.', 1)[1].lower()
        try:
            if ext == 'pth':
                state = torch.load(path, map_location='cpu')
            elif ext == 'json':
                with open(path, 'r') as jf:
                    json_data = json.load(jf)
                # Convert lists to tensors
                state = {k: torch.tensor(v) for k, v in json_data.items()}
            else:
                continue
            weight_dicts.append(state)
        except Exception as e:
            # Skip invalid files
            continue

    if not weight_dicts:
        return jsonify({'error': 'No valid model files to aggregate.'}), 400

    # Ensure all models have same keys
    base_keys = set(weight_dicts[0].keys())
    for wd in weight_dicts[1:]:
        if set(wd.keys()) != base_keys:
            return jsonify({'error': 'Model architecture mismatch among uploaded files.'}), 400

    # ── Load previous global model (if exists) for comparison ──
    old_state = None
    global_path = os.path.join(MODELS_DIR, 'global_model.pth')
    if os.path.exists(global_path):
        try:
            old_state = torch.load(global_path, map_location='cpu')
        except Exception:
            old_state = None

    # Element-wise average
    avg_state = {}
    for key in base_keys:
        stacked = torch.stack([wd[key].float() for wd in weight_dicts], dim=0)
        avg_state[key] = torch.mean(stacked, dim=0)

    # ── Compute weight statistics ──
    # 1) Per-layer stats of the NEW global model
    layer_stats = []
    sorted_keys = sorted(base_keys)
    # Pick a subset of layers to keep JSON small (first 10 + last 5)
    display_keys = sorted_keys[:10] + sorted_keys[-5:] if len(sorted_keys) > 15 else sorted_keys

    for key in display_keys:
        t = avg_state[key].float()
        layer_stats.append({
            'layer': key,
            'mean': round(t.mean().item(), 6),
            'std': round(t.std().item(), 6),
            'min': round(t.min().item(), 6),
            'max': round(t.max().item(), 6),
            'shape': list(t.shape)
        })

    # 2) Weight change from previous global model (L2 distance per layer)
    weight_drift = []
    total_drift = 0.0
    if old_state is not None:
        for key in display_keys:
            if key in old_state:
                diff = (avg_state[key].float() - old_state[key].float())
                l2 = diff.norm().item()
                weight_drift.append({
                    'layer': key,
                    'l2_change': round(l2, 6)
                })
                total_drift += l2

    # 3) Per-client divergence from the new average
    client_divergence = []
    for i, wd in enumerate(weight_dicts):
        total_div = 0.0
        for key in base_keys:
            diff = (wd[key].float() - avg_state[key].float())
            total_div += diff.norm().item()
        client_divergence.append({
            'client': uploaded_files[i],
            'divergence': round(total_div, 4)
        })

    # Save new global model
    torch.save(avg_state, global_path)

    add_log(f'Aggregation round completed with {len(weight_dicts)} client(s).')

    return jsonify({
        'message': f'Aggregation successful — {len(weight_dicts)} client model(s) averaged.',
        'client_count': len(weight_dicts),
        'global_model_path': global_path
    }), 200


@app.route('/api/log-prediction', methods=['POST'])
def log_prediction():
    """Log a prediction result (no image data — just the label + confidence)."""
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided.'}), 400

    label = data.get('label', 'Unknown')
    confidence = data.get('confidence', 0)
    add_log(f'Prediction: {label} ({confidence}% confidence).')

    return jsonify({'message': 'Prediction logged.'}), 200

@app.route('/api/model-info')
def model_info():
    """Return basic metadata about the global model."""
    path = os.path.join(MODELS_DIR, 'global_model.pth')
    if not os.path.exists(path):
        return jsonify({'exists': False})
    
    stat = os.stat(path)
    dt = datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
    size = round(stat.st_size / 1024, 1)
    return jsonify({
        'exists': True,
        'last_updated': dt,
        'size_kb': size
    })


@app.route('/api/weight-summary')
def weight_summary():
    """Return layer-wise statistics for the current global model."""
    path = os.path.join(MODELS_DIR, 'global_model.pth')
    if not os.path.exists(path):
        return jsonify({'error': 'Global model not found.'}), 404
    
    try:
        state = torch.load(path, map_location='cpu')
        stats = []
        # Filter for weight/bias tensors (skip num_batches_tracked etc.)
        for name, tensor in state.items():
            if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
                continue
            if 'num_batches_tracked' in name:
                continue
            
            t = tensor.float()
            stats.append({
                'layer': name,
                'shape': list(t.shape),
                'mean': round(t.mean().item(), 6),
                'std': round(t.std().item(), 6),
                'min': round(t.min().item(), 6),
                'max': round(t.max().item(), 6)
            })
        
        # Sort by layer name and pick a subset if too large
        stats.sort(key=lambda x: x['layer'])
        # Pick first 15 + last 5 layers for a balanced view
        if len(stats) > 20:
            display_stats = stats[:15] + [{'layer': '...', 'shape': [], 'mean': '-', 'std': '-', 'min': '-', 'max': '-'}] + stats[-5:]
        else:
            display_stats = stats
            
        return jsonify({'layers': display_stats, 'count': len(stats)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
