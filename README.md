# 🐱🐶 Cat vs Dog Image Classifier

Classifies an uploaded photo as a cat or a dog using a Convolutional Neural Network (CNN)
built with TensorFlow/Keras.

**🔗 Live demo:** [https://cat-dog-image-classifier-izs5.onrender.com]
---

## Problem

Telling cats and dogs apart is easy for people but hard to describe with fixed rules: fur,
ears, pose, lighting and background all vary wildly between photos. This project trains a
CNN that learns those visual patterns directly from images, trained on the
Cats vs Dogs (`PetImages`) dataset (~25,000 labelled photos).

## Approach

1. **Data loading** — loaded the images from folders with
   `image_dataset_from_directory`, resized every image to 128×128 and split the data
   70% training / 30% validation (24,998 images → 17,499 train / 7,499 validation).
2. **Preprocessing** — pixel scaling (`Rescaling(1/255)`) is built into the model itself, so
   the saved model accepts raw 0–255 images and no separate preprocessing is needed at
   prediction time.
3. **Modeling** — built a CNN with three Conv2D + MaxPooling blocks (32 → 64 → 128
   filters), followed by a Dense(128) layer, Dropout(0.5) to reduce overfitting, and a
   single sigmoid output neuron for binary classification.
4. **Training** — Adam optimizer (learning rate 0.001), binary cross-entropy loss, up to
   15 epochs with `EarlyStopping` on validation loss (patience 3,
   best weights restored).
5. **Deployment** — saved the trained model as a `.keras` file and served it through a
   Flask app with an image-upload page, hosted on Render.

## Results

Training stopped early at epoch 9, and the weights from the best epoch (epoch 6, lowest
validation loss) were restored:

| Metric | Training | Validation |
|---|---|---|
| Accuracy | 0.8490 | **0.8777** |
| Loss | 0.3410 | **0.2923** |

Validation loss started rising after epoch 6 while training accuracy kept climbing
(0.91 by epoch 9), a sign the model was beginning to overfit — which is exactly what early
stopping was used to catch.

## Project structure

```
├── image.ipynb                              # data loading, training, evaluation
├── app.py                                   # Flask app (upload page + /predict API)
├── cat_dog_cnn.keras                        # saved trained model
├── requirements.txt
├── render.yaml                              # Render deployment settings
├── .python-version                          # Python version used on Render
└── .gitignore
```

> The raw image dataset is not included in this repo because of its size.

## Run locally

```bash
git clone https://github.com/YOUR_USERNAME/cat-dog-classifier.git
cd cat-dog-classifier
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000, upload a cat or dog photo and click **Predict**.

## Tech stack

Python · TensorFlow / Keras · NumPy · Pillow · Flask · Gunicorn · Render

## Author

*M Virani · mvirani878[https://github.com/mvirani878]*
