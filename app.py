import io
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from flask import Flask, Response, jsonify, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

import keras

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit

MODEL_PATH = os.path.join(os.path.dirname(__file__), "cat_dog_cnn.keras")
model = keras.models.load_model(MODEL_PATH)

# image_dataset_from_directory sorts folders alphabetically: Cat=0, Dog=1
# Warm-up run so the first real request isn't slow.
model.predict(np.zeros((1, 128, 128, 3), dtype="float32"), verbose=0)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cat or Dog? Let AI Decide</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#040b1f;
    --panel:rgba(255,255,255,.04);
    --panel-solid:#0d1a38;
    --line:rgba(96,165,250,.28);
    --text:#f2f3fb;
    --muted:#9aa0c3;
    --purple:#3b82f6;
    --purple-2:#1f4fd1;
    --soft:#93c5fd;
    --blue:#38bdf8;
    --err:#ff8a84;
    --font:"Plus Jakarta Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  }
  *{box-sizing:border-box}
  html,body{margin:0}
  body{
    font-family:var(--font);
    color:var(--text);
    min-height:100vh;
    background:
      radial-gradient(70vmax 45vmax at 5% -10%, rgba(59,130,246,.35), transparent 60%),
      radial-gradient(60vmax 40vmax at 100% 110%, rgba(56,189,248,.14), transparent 60%),
      var(--bg);
    padding:48px 20px 56px;
  }
  .wrap{max-width:1000px;margin:0 auto}
  h1{
    font-size:clamp(2.2rem,6.5vw,3.6rem);
    font-weight:800;letter-spacing:-.035em;line-height:1.05;margin:0 0 14px;
  }
  .lead{color:var(--muted);font-size:1.02rem;margin:0 0 40px;max-width:60ch;line-height:1.55}

  .cols{display:grid;grid-template-columns:1fr 1fr;gap:44px;align-items:start}
  @media (max-width:820px){.cols{grid-template-columns:1fr;gap:32px}}

  .step{display:flex;gap:12px;align-items:baseline;margin:0 0 6px;font-size:1.05rem;font-weight:700}
  .step b{font-size:.85rem;font-weight:700}
  .hint{margin:0 0 16px;color:var(--muted);font-size:.9rem;line-height:1.45}

  /* upload */
  .drop{
    display:block;position:relative;cursor:pointer;
    border:1.5px dashed rgba(96,165,250,.55);
    border-radius:14px;padding:26px 18px;text-align:center;
    background:var(--panel);
    transition:background .15s,border-color .15s;
  }
  .drop:hover,.drop.over{background:rgba(59,130,246,.12);border-color:var(--soft)}
  .drop:focus-within{outline:3px solid var(--soft);outline-offset:3px}
  .drop input{position:absolute;opacity:0;width:1px;height:1px}
  .drop .t{font-weight:600;font-size:.98rem}
  .drop .s{color:var(--muted);font-size:.85rem;margin-top:4px}
  .drop .browse{
    display:inline-block;margin-top:14px;padding:8px 18px;border-radius:10px;
    background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.14);
    font-size:.88rem;font-weight:600;
  }

  .chip{
    display:none;align-items:center;gap:10px;margin-top:12px;
    background:var(--panel-solid);border:1px solid var(--line);border-radius:12px;padding:10px 12px;
  }
  .chip.show{display:flex}
  .chip .ico{flex:none;width:30px;height:30px;border-radius:8px;background:rgba(59,130,246,.25);display:grid;place-items:center}
  .chip .nm{min-width:0;flex:1}
  .chip .nm div:first-child{font-weight:600;font-size:.9rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .chip .nm div:last-child{color:var(--muted);font-size:.78rem}
  .chip button.x{
    all:unset;cursor:pointer;color:var(--muted);width:28px;height:28px;border-radius:8px;
    display:grid;place-items:center;font-size:1.1rem;line-height:1;
  }
  .chip button.x:hover{background:rgba(255,255,255,.1);color:#fff}
  .chip button.x:focus-visible{outline:2px solid var(--soft)}

  #preview{display:none;width:100%;max-height:340px;object-fit:cover;border-radius:14px;margin-top:14px;border:1px solid var(--line)}
  #preview.show{display:block}
  .dims{display:none;margin:10px 0 0;color:var(--muted);font-size:.85rem}
  .dims.show{display:block}

  .btns{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:18px}
  .btn{
    font-family:var(--font);font-size:.92rem;font-weight:600;color:#fff;cursor:pointer;
    padding:13px 14px;border-radius:12px;border:1px solid var(--line);
    background:linear-gradient(180deg,#4d8dff,var(--purple-2));
    transition:transform .1s,filter .15s,opacity .15s;
  }
  .btn.alt{background:rgba(59,130,246,.22)}
  .btn:hover:not(:disabled){filter:brightness(1.12)}
  .btn:active:not(:disabled){transform:scale(.985)}
  .btn:focus-visible{outline:3px solid var(--soft);outline-offset:3px}
  .btn:disabled{opacity:.4;cursor:not-allowed}

  .status{display:none;align-items:center;gap:10px;margin-top:16px;color:var(--muted);font-size:.9rem;line-height:1.4}
  .status.show{display:flex}
  .spin{flex:none;width:18px;height:18px;border-radius:50%;border:3px solid rgba(255,255,255,.15);border-top-color:var(--soft);animation:spin .8s linear infinite}
  @keyframes spin{to{transform:rotate(360deg)}}
  .error{display:none;margin-top:16px;padding:12px 14px;border-radius:12px;background:rgba(255,90,80,.12);border:1px solid rgba(255,90,80,.35);color:var(--err);font-size:.9rem;line-height:1.45}
  .error.show{display:block}

  /* result */
  .card{
    background:linear-gradient(180deg,rgba(59,130,246,.16),rgba(59,130,246,.06));
    border:1px solid var(--line);border-radius:16px;padding:20px 22px;
  }
  .card.empty{background:var(--panel);border-style:dashed;color:var(--muted);font-size:.92rem;line-height:1.5}
  .eyebrow{font-size:.74rem;font-weight:700;letter-spacing:.12em;color:var(--soft);text-transform:uppercase}
  .verdict{font-size:1.7rem;font-weight:800;margin:8px 0 6px;letter-spacing:-.01em}
  .conf{color:#d4d7ee;font-size:.92rem}
  .note{margin-top:10px;color:var(--muted);font-size:.85rem;line-height:1.45}
  .barlabel{margin:18px 0 8px;font-size:.88rem;font-weight:600}
  .bar{height:8px;border-radius:99px;background:rgba(255,255,255,.12);overflow:hidden}
  .bar i{display:block;height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,#38bdf8,#3b82f6);transition:width .8s cubic-bezier(.2,.8,.2,1)}
  .tiles{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:16px}
  .tile{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px}
  .tile .k{color:var(--muted);font-size:.84rem}
  .tile .v{margin-top:4px;font-weight:800;font-size:1.05rem}
  .tile.win{border-color:var(--soft);background:rgba(59,130,246,.14)}
  #resultBox{display:none}
  #resultBox.show{display:block}
  #emptyBox.hide{display:none}

  /* recent */
  h2{font-size:1.6rem;font-weight:800;letter-spacing:-.02em;margin:48px 0 14px}
  .recent{display:grid;gap:10px}
  .item{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;font-size:.9rem}
  .item .m{color:var(--muted);font-size:.82rem}
  .item .c{font-weight:700;margin:3px 0}
  .none{color:var(--muted);font-size:.92rem}
  footer{margin-top:40px;padding-top:18px;border-top:1px solid rgba(255,255,255,.08);color:var(--muted);font-size:.82rem;line-height:1.55}

  @media (prefers-reduced-motion:reduce){.bar i,.btn,.drop{transition:none}.spin{animation-duration:2s}}
</style>
</head>
<body>
<div class="wrap">
  <h1>Cat or Dog? Let AI Decide</h1>
  <p class="lead">Upload an image and let our CNN model identify whether it is a Cat or Dog.</p>

  <div class="cols">
    <section>
      <h3 class="step"><b>01</b> Upload an image</h3>
      <p class="hint">Choose a clear pet photo. Supported formats: JPG, JPEG, PNG and WebP.</p>

      <label class="drop" id="drop">
        <input type="file" id="file" accept="image/*">
        <div class="t">Drag and drop your image here</div>
        <div class="s">or click to browse your device</div>
        <span class="browse">Browse files</span>
      </label>

      <div class="chip" id="chip">
        <div class="ico" aria-hidden="true">🖼️</div>
        <div class="nm"><div id="fname"></div><div id="fsize"></div></div>
        <button class="x" id="remove" type="button" aria-label="Remove image">✕</button>
      </div>

      <img id="preview" alt="Your selected photo">
      <p class="dims" id="dims"></p>

      <div class="btns">
        <button class="btn" id="go" type="button" disabled>✨ Predict image</button>
        <button class="btn alt" id="reset" type="button">↺ Clear / reset</button>
      </div>

      <div class="status" id="status" role="status" aria-live="polite">
        <div class="spin" aria-hidden="true"></div><span id="statusText">Looking closely…</span>
      </div>
      <div class="error" id="error" role="alert"></div>
    </section>

    <section aria-live="polite">
      <h3 class="step"><b>02</b> Prediction result</h3>
      <p class="hint">Your AI-powered classification and confidence will appear here.</p>

      <div class="card empty" id="emptyBox">Add a photo on the left and press Predict image.</div>

      <div id="resultBox">
        <div class="card">
          <div class="eyebrow" id="eyebrow">Your image is most likely a</div>
          <div class="verdict" id="verdict"></div>
          <div class="conf" id="conf"></div>
          <div class="note" id="note"></div>
        </div>
        <div class="barlabel">Prediction confidence</div>
        <div class="bar"><i id="barFill"></i></div>
        <div class="tiles">
          <div class="tile" id="tileDog"><div class="k">🐶 Dog probability</div><div class="v" id="pDog"></div></div>
          <div class="tile" id="tileCat"><div class="k">🐱 Cat probability</div><div class="v" id="pCat"></div></div>
        </div>
      </div>
    </section>
  </div>

  <h2>Recent predictions</h2>
  <div class="recent" id="recent"><div class="none">No predictions yet. Your latest results will be listed here.</div></div>

  <footer>
    Trained on about 25,000 labelled cat and dog photos, the model gets roughly 88% of new photos right.
    It only knows cats and dogs, so other animals will still get one of the two answers.
  </footer>
</div>

<script>
const $ = id => document.getElementById(id);
const drop = $('drop'), fileInput = $('file'), preview = $('preview');
const go = $('go'), statusBox = $('status'), statusText = $('statusText');
const errorBox = $('error');
let chosen = null;
const recents = [];

function showError(msg){ errorBox.textContent = msg; errorBox.classList.add('show'); }
function clearResult(){
  errorBox.classList.remove('show');
  $('resultBox').classList.remove('show');
  $('emptyBox').classList.remove('hide');
}
function fmtSize(n){ return n < 1048576 ? (n/1024).toFixed(1) + ' KB' : (n/1048576).toFixed(1) + ' MB'; }

function setFile(f){
  if(!f) return;
  if(!f.type.startsWith('image/')){ clearResult(); showError('That file is not an image. Choose a JPG, PNG or WebP photo.'); return; }
  chosen = f;
  clearResult();
  $('fname').textContent = f.name; $('fsize').textContent = fmtSize(f.size);
  $('chip').classList.add('show');
  preview.onload = () => { $('dims').textContent = `Image dimensions: ${preview.naturalWidth} × ${preview.naturalHeight} px`; $('dims').classList.add('show'); };
  preview.src = URL.createObjectURL(f);
  preview.classList.add('show');
  go.disabled = false;
}
function resetAll(){
  chosen = null; fileInput.value = '';
  preview.classList.remove('show'); preview.removeAttribute('src');
  $('chip').classList.remove('show'); $('dims').classList.remove('show');
  go.disabled = true; clearResult();
}

fileInput.addEventListener('change', () => setFile(fileInput.files[0]));
$('remove').addEventListener('click', resetAll);
$('reset').addEventListener('click', resetAll);
['dragenter','dragover'].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add('over'); }));
['dragleave','drop'].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', ev => setFile(ev.dataTransfer.files[0]));

// Shrink big photos before upload: faster, and the model only needs 128x128 anyway.
async function shrink(f){
  try{
    const bmp = await createImageBitmap(f);
    const s = Math.min(1, 512 / Math.max(bmp.width, bmp.height));
    const c = document.createElement('canvas');
    c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
    c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
    return (await new Promise(r => c.toBlob(r, 'image/jpeg', 0.9))) || f;
  }catch(_){ return f; }
}

function renderRecents(){
  const box = $('recent'); box.textContent = '';
  recents.forEach(r => {
    const d = document.createElement('div'); d.className = 'item';
    const m = document.createElement('div'); m.className = 'm'; m.textContent = `${r.time} · ${r.name}`;
    const c = document.createElement('div'); c.className = 'c'; c.textContent = `${r.emoji} ${r.label}`;
    const p = document.createElement('div'); p.className = 'm'; p.textContent = `Confidence: ${r.conf}%`;
    d.append(m, c, p); box.append(d);
  });
}

function show(d, name){
  const cat = d.cat * 100, dog = d.dog * 100;
  const isDog = dog > cat, top = Math.max(cat, dog);
  const label = isDog ? 'Dog' : 'Cat', emoji = isDog ? '🐶' : '🐱';
  const close = top < 65;

  $('eyebrow').textContent = close ? 'Your image might be a' : 'Your image is most likely a';
  $('verdict').textContent = `${emoji} ${label}`;
  $('conf').textContent = `Model confidence: ${top.toFixed(2)}%`;
  $('note').textContent = close ? 'The model is unsure about this one. Try a clearer photo where the animal fills the frame.' : '';
  $('pDog').textContent = dog.toFixed(2) + '%';
  $('pCat').textContent = cat.toFixed(2) + '%';
  $('tileDog').classList.toggle('win', isDog);
  $('tileCat').classList.toggle('win', !isDog);

  $('emptyBox').classList.add('hide');
  $('resultBox').classList.add('show');
  const bar = $('barFill'); bar.style.width = '0%';
  requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.width = top + '%'; }));

  recents.unshift({ time: new Date().toLocaleTimeString([], {hour12:false}), name, label, emoji, conf: top.toFixed(2) });
  if(recents.length > 5) recents.pop();
  renderRecents();
}

go.addEventListener('click', async () => {
  if(!chosen) return;
  clearResult();
  go.disabled = true;
  statusText.textContent = 'Looking closely…';
  statusBox.classList.add('show');
  const slow = setTimeout(() => {
    statusText.textContent = 'Waking up the server. The first photo can take up to a minute.';
  }, 6000);
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 120000);

  try{
    const fd = new FormData();
    fd.append('image', await shrink(chosen), 'photo.jpg');
    const r = await fetch('/predict', { method:'POST', body: fd, signal: ctrl.signal });
    let data = null;
    try{ data = await r.json(); }catch(_){}
    if(!r.ok || !data){
      showError((data && data.error) || 'The server had a problem with that photo. Wait a moment and try again.');
    }else{
      show(data, chosen.name);
    }
  }catch(e){
    showError(e.name === 'AbortError'
      ? 'The server took too long to answer. It may still be starting up, so try again in a minute.'
      : 'Could not reach the server. Check your connection and try again.');
  }finally{
    clearTimeout(slow); clearTimeout(timer);
    statusBox.classList.remove('show');
    go.disabled = !chosen;
  }
});
</script>
</body>
</html>
"""


@app.get("/")
def home():
    return Response(PAGE, mimetype="text/html")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify(error="No photo was uploaded. Choose an image and try again."), 400
    try:
        img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify(error="That file could not be read as an image. Try a JPG or PNG."), 400

    img = img.resize((128, 128))
    arr = np.expand_dims(np.asarray(img, dtype="float32"), axis=0)  # model rescales internally

    p_dog = float(model.predict(arr, verbose=0)[0][0])
    return jsonify(cat=1 - p_dog, dog=p_dog)


@app.errorhandler(Exception)
def handle_error(e):
    # Always answer with JSON so the page can show a clear message.
    if isinstance(e, HTTPException):
        msg = "That photo is too large. Use one under 8 MB." if e.code == 413 else e.description
        return jsonify(error=msg), e.code
    app.logger.exception("Unhandled error")
    return jsonify(error="Something went wrong on the server. Try again in a moment."), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
