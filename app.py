import os
import uuid
import torch
import numpy as np
import librosa
from flask import Flask, request, jsonify
from flask_cors import CORS
import ffmpeg

from transformers import Wav2Vec2FeatureExtractor, HubertForSequenceClassification
from peft import PeftModel, PeftConfig

# ========================= CONFIG =========================
MODEL_PATH = "models/hubert_lora_ser_final"
UPLOAD_FOLDER = "uploads"
MAX_DURATION = 5
SAMPLING_RATE = 16000

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
CORS(app)  # Allow frontend (React) to connect

# ========================= LOAD MODEL ONCE =========================
print("Loading model and feature extractor...")

try:
    # Load PEFT config (LoRA)
    peft_config = PeftConfig.from_pretrained(MODEL_PATH)

    # Load feature extractor
    try:
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_PATH)
    except:
        print("Local preprocessor not found → using default Hubert one")
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-large-ls960-ft")

    # Fixed 6 emotions (exactly matches your training)
    labels = ["angry", "fearful", "happy", "sad", "neutral", "disgust"]
    id2label = {i: label for i, label in enumerate(labels)}
    label2id = {label: i for i, label in enumerate(labels)}

    # Load base Hubert with correct number of labels
    base_model = HubertForSequenceClassification.from_pretrained(
        peft_config.base_model_name_or_path,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True
    )

    # Load your trained LoRA weights
    model = PeftModel.from_pretrained(base_model, MODEL_PATH)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Model successfully loaded on {device}!")

except Exception as e:
    print("FATAL ERROR: Could not load model!")
    print(e)
    exit(1)

# ========================= AUDIO PREPROCESSING =========================
def preprocess_audio(filepath):
    try:
        speech, sr = librosa.load(filepath, sr=SAMPLING_RATE)
        # Trim silence
        speech, _ = librosa.effects.trim(speech, top_db=30)
        # Pad or truncate to exactly 5 seconds
        target_len = SAMPLING_RATE * MAX_DURATION
        if len(speech) > target_len:
            speech = speech[:target_len]
        else:
            speech = np.pad(speech, (0, target_len - len(speech)), mode='constant')
        return speech
    except Exception as e:
        print(f"Preprocessing error: {e}")
        return None

# ========================= PREDICTION FUNCTION =========================
def predict_emotion(audio_filepath):
    speech = preprocess_audio(audio_filepath)
    if speech is None:
        return None

    inputs = feature_extractor(
        speech,
        sampling_rate=SAMPLING_RATE,
        return_tensors="pt",
        padding=True
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.nn.functional.softmax(logits, dim=-1).cpu().numpy()[0]

    results = {}
    for i, prob in enumerate(probs):
        label = id2label[i]
        results[label] = round(float(prob), 4)

    # Sort by probability descending
    results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
    return results

# ========================= ROUTES =========================

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Save with unique name
    ext = file.filename.rsplit(".", 1)[-1] if "." in file.filename else "wav"
    unique_name = f"{uuid.uuid4()}.{ext}"
    temp_path = os.path.join(UPLOAD_FOLDER, unique_name)
    file.save(temp_path)

    # If it's a video → extract audio
    if ext.lower() in ["mp4", "mov", "avi", "mkv", "webm"]:
        audio_path = temp_path.rsplit(".", 1)[0] + ".wav"
        try:
            ffmpeg.input(temp_path).output(audio_path, acodec="pcm_s16le", ar=SAMPLING_RATE, loglevel="error").run(overwrite_output=True)
            os.remove(temp_path)
            temp_path = audio_path
        except Exception as e:
            os.remove(temp_path)
            return jsonify({"error": "Video to audio conversion failed"}), 500

    # Run prediction
    result = predict_emotion(temp_path)

    # Clean up
    if os.path.exists(temp_path):
        os.remove(temp_path)

    if result is None:
        return jsonify({"error": "Failed to process audio"}), 500

    return jsonify(result)


@app.route("/upload_batch", methods=["POST"])
def upload_batch():
    if "files" not in request.files:
        return jsonify({"error": "No files"}), 400

    files = request.files.getlist("files")
    uploaded = []

    for file in files:
        if file.filename == "":
            continue
        ext = file.filename.rsplit(".", 1)[-1] if "." in file.filename else "wav"
        unique_name = f"{uuid.uuid4()}.{ext}"
        filepath = os.path.join(UPLOAD_FOLDER, unique_name)
        file.save(filepath)
        uploaded.append({"name": file.filename, "id": unique_name})

    return jsonify({"uploaded": uploaded})


@app.route("/list_batch", methods=["GET"])
def list_batch():
    files = os.listdir(UPLOAD_FOLDER)
    file_list = []
    for f in files:
        full_path = os.path.join(UPLOAD_FOLDER, f)
        file_list.append({
            "id": f,
            "name": f.split("_", 1)[-1] if "_" in f else f,
            "size": os.path.getsize(full_path)
        })
    return jsonify({"files": file_list})


@app.route("/predict_batch/<file_id>", methods=["GET"])
def predict_batch(file_id):
    filepath = os.path.join(UPLOAD_FOLDER, file_id)
    if not os.path.exists(filepath):
        return jsonify({"error": "File not found"}), 404

    result = predict_emotion(filepath)
    if result is None:
        return jsonify({"error": "Prediction failed"}), 500

    return jsonify({"file": file_id, "emotions": result})


@app.route("/")
def health():
    return jsonify({"status": "Backend is running!", "device": device})


if __name__ == "__main__":
    print("Server starting at http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)