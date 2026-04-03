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
HISTORY_FILE = os.path.join(os.path.dirname(__file__), 'aggregation_history.json')
PREDICTIONS_FILE = os.path.join(os.path.dirname(__file__), 'prediction_history.json')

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
aggregation_history = _load_json(HISTORY_FILE, [])
prediction_history = _load_json(PREDICTIONS_FILE, [])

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

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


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

    num_clients = len(weight_dicts)
    num_layers = len(base_keys)
    model_size_kb = round(os.path.getsize(global_path) / 1024, 1)

    # Record aggregation round with weight stats
    round_info = {
        'round': len(aggregation_history) + 1,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'num_clients': num_clients,
        'num_layers': num_layers,
        'model_size_kb': model_size_kb,
        'client_files': uploaded_files,
        'layer_stats': layer_stats,
        'weight_drift': weight_drift,
        'total_drift': round(total_drift, 4),
        'client_divergence': client_divergence
    }
    aggregation_history.append(round_info)
    _save_json(HISTORY_FILE, aggregation_history)

    add_log(f'Aggregation round {round_info["round"]}: {num_clients} client(s), {num_layers} layers, {model_size_kb} KB, drift={round(total_drift, 4)}.')

    return jsonify({
        'message': f'Aggregation successful — {num_clients} client model(s) averaged.',
        'client_count': num_clients,
        'global_model_path': global_path
    }), 200


@app.route('/api/dashboard-stats')
def dashboard_stats():
    """Return aggregation history and system stats for the dashboard."""
    # Current model info
    model_path = os.path.join(MODELS_DIR, 'global_model.pth')
    model_exists = os.path.exists(model_path)
    model_size_kb = round(os.path.getsize(model_path) / 1024, 1) if model_exists else 0

    # Count current uploads
    current_uploads = [f for f in os.listdir(UPLOADS_DIR) if os.path.isfile(os.path.join(UPLOADS_DIR, f))]

    return jsonify({
        'model_exists': model_exists,
        'model_size_kb': model_size_kb,
        'current_uploads': len(current_uploads),
        'total_rounds': len(aggregation_history),
        'history': aggregation_history,
        'logs': activity_log,
        'predictions': prediction_history,
        'prediction_summary': {
            'total': len(prediction_history),
            'pneumonia': sum(1 for p in prediction_history if str(p.get('label', '')).lower() == 'pneumonia'),
            'normal': sum(1 for p in prediction_history if str(p.get('label', '')).lower() == 'normal')
        }
    })


@app.route('/api/log-prediction', methods=['POST'])
def log_prediction():
    """Log a prediction result (no image data — just the label + confidence)."""
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided.'}), 400

    entry = {
        'id': len(prediction_history) + 1,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'label': data.get('label', 'Unknown'),
        'confidence': data.get('confidence', 0),
    }
    prediction_history.append(entry)
    _save_json(PREDICTIONS_FILE, prediction_history)
    add_log(f'Prediction #{entry["id"]}: {entry["label"]} ({entry["confidence"]}% confidence).')

    return jsonify({'message': 'Prediction logged.', 'entry': entry}), 200


@app.route('/api/prediction-history')
def get_prediction_history():
    """Return last 10 predictions."""
    return jsonify({'predictions': prediction_history[-10:], 'total': len(prediction_history)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
