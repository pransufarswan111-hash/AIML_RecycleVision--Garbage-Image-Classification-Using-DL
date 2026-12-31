import joblib
import streamlit as st
import torch
from PIL import Image, ImageOps
from torchvision import transforms

st.set_page_config(page_title = "Garbage Classification System", page_icon = "♻️", layout = "wide")

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]


@st.cache_resource
def load_bundle():
  bundle = joblib.load("garbage_model.joblib")
  bundle["model"].eval()
  return bundle


def get_transforms(name):
  if name == "LeNet-5":
    first = [transforms.Grayscale(), transforms.Resize((28,28))]
    norm = transforms.Normalize([0.5],[0.5])
  else:
    first = [transforms.Resize((224,224))]
    norm = transforms.Normalize(mean,std)

  train_transform = transforms.Compose(first + [transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
  test_transform = transforms.Compose(first + [transforms.ToTensor(), norm])
  return train_transform, test_transform
### ----------------------------------------------------------------
import base64
from pathlib import Path

# change this to your image file name (keep it in the same folder as app.py)
sidebar_image = Path(__file__).parent / "profile.jpeg"

if sidebar_image.is_file():
  data = base64.b64encode(sidebar_image.read_bytes()).decode()
  ext = "png" if sidebar_image.suffix.lower() == ".png" else "jpeg"

  st.sidebar.markdown(
    f"""
    <div style="text-align:center; margin-bottom:15px;">
      <img src="data:image/{ext};base64,{data}"
           style="width:220px; height:220px; border-radius:50%;
                  object-fit:cover; border:4px solid #2e7d32;">
    </div>
    """,
    unsafe_allow_html = True
  )
else:
  st.sidebar.warning(f"Image not found: {sidebar_image.name}")

  ###_____________________
st.sidebar.title("♻️ Navigation")
page = st.sidebar.radio("Go to", ["🏠 Introduction", "🧪 Model Prediction", "📊 Model Comparison", "👤 Creator Info"])

if page == "🏠 Introduction":
  st.title("♻️ Garbage Image Classification Using Deep Learning")
  st.markdown("""
## 📌 Project Overview
Manual garbage segregation is slow and error-prone.
This project classifies garbage images automatically using deep learning.

### 🧠 Models Implemented
- MobileNetV2
- EfficientNetB0
- ResNet50
- LeNet-5
""")

elif page == "🧪 Model Prediction":
  st.title("🧪 Live Garbage Classification")
  bundle = load_bundle()
  best_name = bundle["best"]
  classes = bundle["classes"]
  st.caption(f"Using {best_name}, the model with the highest validation accuracy.")

  uploaded_file = st.file_uploader("Upload a garbage image (JPG / PNG)", type = ["jpg", "jpeg", "png"])

  if uploaded_file is not None:
    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    st.image(image, caption = "Uploaded Image", width = 300)

    model = bundle["model"]
    model.eval()
    transform = get_transforms(best_name)[1]

    with torch.no_grad():
      logits = model(transform(image).unsqueeze(0))
      probs = torch.softmax(logits, dim = 1)[0]

    values, indices = torch.topk(probs, 3)

    st.success(f"### 🗑️ Predicted Category: **{classes[indices[0]].upper()}**")
    st.info(f"Confidence: **{values[0].item()*100:.2f}%**")

    st.subheader("🔝 Top 3 Predictions")
    for value, index in zip(values.tolist(), indices.tolist()):
      st.write(f"{classes[index].upper()} : {value*100:.2f}%")

elif page == "📊 Model Comparison":
  st.title("📊 Model Comparison & Selection")
  bundle = load_bundle()
  st.table([{"Model": name, "Validation Accuracy": f"{acc:.2%}"} for name, acc in bundle["val_acc"].items()])
  st.markdown(f"**{bundle['best']}** was selected. Its test accuracy is **{bundle['test_acc']:.2%}**.")

else:
  st.title("👤 Creator Information")
  st.markdown("""
### 🎓 Project Developed By
**Pransu Farswan**

### 🛠️ Technologies Used
- Python
- PyTorch & torchvision
- Transfer Learning
- Streamlit

### 🌱 Future Scope
- Real-time camera-based classification
- Mobile application integration
- Smart waste management systems
""")
