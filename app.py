import streamlit as st
from streamlit_drawable_canvas import st_canvas
import cv2
import numpy as np
import torch
from model import Net  # Import our architecture

# --- 1. Load Model Logic ---
@st.cache_resource
def load_pytorch_model():
    # Initialize the architecture
    model = Net()
    # Load the trained weights
    # map_location ensures it loads on CPU even if trained on GPU
    model.load_state_dict(torch.load('mnist_cnn.pt', map_location=torch.device('cpu')))
    model.eval() # Set to evaluation mode (disables Dropout)
    return model

# Load the model once
model = load_pytorch_model()

# --- 2. Smart Preprocessing Function ---
def smart_resize(img):
    # Find the bounding box of the drawing
    coords = cv2.findNonZero(img)
    x, y, w, h = cv2.boundingRect(coords)
    
    # Crop and Resize
    cropped = img[y:y+h, x:x+w]
    if w > h:
        new_w, new_h = 20, int(h * (20/w))
    else:
        new_h, new_w = 20, int(w * (20/h))
    
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Center on 28x28 canvas
    final_img = np.zeros((28, 28), dtype=np.uint8)
    y_off, x_off = (28-new_h)//2, (28-new_w)//2
    final_img[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    return final_img

# --- 3. UI Layout ---
st.title("PyTorch Digit Recognizer")

col1, col2 = st.columns(2)

with col1:
    canvas_result = st_canvas(
        fill_color="rgba(255, 165, 0, 0.3)",
        stroke_width=15,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=200, width=200,
        drawing_mode="freedraw",
        key="canvas",
    )

with col2:
    if canvas_result.image_data is not None:
        # Convert to grayscale
        img = cv2.cvtColor(canvas_result.image_data, cv2.COLOR_RGBA2GRAY)
        
        if np.sum(img) > 0:
            # Preprocess
            processed = smart_resize(img)
            
            # Convert to PyTorch Tensor
            # Normalize to match training (Mean=0.1307, Std=0.3081)
            tensor_img = torch.tensor(processed, dtype=torch.float32) / 255.0
            tensor_img = (tensor_img - 0.1307) / 0.3081
            tensor_img = tensor_img.unsqueeze(0).unsqueeze(0) # Shape: [1, 1, 28, 28]

            # Predict
            with torch.no_grad():
                output = model(tensor_img)
                prediction = output.argmax(dim=1, keepdim=True).item()
                confidence = torch.exp(output).max().item() * 100

            st.metric("Prediction", f"{prediction}")
            st.write(f"Confidence: {confidence:.2f}%")
            st.image(processed, caption="Processed Input", width=100)