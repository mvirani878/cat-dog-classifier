import io
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from flask import Flask, jsonify, render_template_string, request
from PIL import Image

import keras

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

MODEL_PATH = os.path.join(os.path.dirname(__file__), "cat_dog_cnn.keras")
model = keras.models.load_model(MODEL_PATH)

# image_dataset_from_directory sorts folders alphabetically: Cat=0, Dog=1
CLASS_NAMES = ["Cat", "Dog"]

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cat vs Dog Classifier</title>
<style>
  body{font-family:system-ui,sans-serif;max-width:480px;margin:40px auto;padding:0 16px;text-align:center}
  img{max-width:100%;border-radius:12px;margin-top:16px}
  button{padding:10px 20px;border:0;border-radius:8px;background:#2563eb;color:#fff;font-size:16px;cursor:pointer}
  #result{font-size:22px;margin-top:16px;font-weight:600}
</style>
</head>
<body>
  <h1>🐱 Cat or Dog? 🐶</h1>
  <input type="file" id="file" accept="image/*"><br><br>
  <button onclick="predict()">Predict</button>
  <div id="result"></div>
  <img id="preview" hidden>
<script>
const fileInput = document.getElementById('file');
fileInput.onchange = () => {
  const f = fileInput.files[0];
  if (!f) return;
  const p = document.getElementById('preview');
  p.src = URL.createObjectURL(f); p.hidden = false;
};
async function predict() {
  const f = fileInput.files[0];
  const out = document.getElementById('result');
  if (!f) { out.textContent = 'Choose an image first.'; return; }
  out.textContent = 'Thinking...';
  const fd = new FormData(); fd.append('image', f);
  const r = await fetch('/predict', {method:'POST', body: fd});
  const d = await r.json();
  out.textContent = r.ok ? `${d.label} (${(d.confidence*100).toFixed(1)}% sure)` : d.error;
}
</script>
</body>
</html>
"""


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify(error="No image uploaded"), 400
    try:
        img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    except Exception:
        return jsonify(error="That file isn't a valid image"), 400

    img = img.resize((128, 128))
    arr = np.expand_dims(np.asarray(img, dtype="float32"), axis=0)  # model rescales internally

    p = float(model.predict(arr, verbose=0)[0][0])
    label = CLASS_NAMES[1] if p >= 0.5 else CLASS_NAMES[0]
    confidence = p if p >= 0.5 else 1 - p
    return jsonify(label=label, confidence=confidence)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
