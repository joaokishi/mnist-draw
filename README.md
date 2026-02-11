# ✍️ MNIST Digit Recognizer

A real-time handwritten digit recognition app built with **PyTorch** and **Streamlit**. draw a digit on the canvas, and the Convolutional Neural Network (CNN) predicts it instantly.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mnist-draw.streamlit.app/)

## 🚀 Features
- **Interactive Canvas:** Draw directly in the browser using `streamlit-drawable-canvas`.
- **Real-time Prediction:** Instant inference using a pre-trained PyTorch model.
- **Smart Preprocessing:** Automatically crops and centers your drawing to match MNIST data standards for higher accuracy.
- **Confidence Score:** Shows the model's certainty for each prediction.

## 🛠️ Tech Stack
- **Python 3.10+**
- **PyTorch** (Model Training & Inference)
- **Streamlit** (Web Interface)
- **OpenCV** (Image Preprocessing)
- **NumPy** (Matrix Operations)

## 📂 Project Structure
```text
📦 mnist-digit-recognizer
 ┣ 📜 app.py              # Main Streamlit application
 ┣ 📜 model.py            # PyTorch CNN architecture definition
 ┣ 📜 train.py            # Script to train the model (GPU supported)
 ┣ 📜 mnist_cnn.pt        # Trained model weights
 ┣ 📜 requirements.txt    # Dependencies for deployment
 ┗ 📜 README.md           # Project documentation
