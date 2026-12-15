# -*- coding: utf-8 -*-
import os
import base64
import streamlit as st
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

#Page configuration and Title
st.set_page_config(page_title = "PackEat Checkout Interface", layout = "centered")


#Hardcoded configuration mappings (point directly to local paths)
WEIGHTS_DIR = r"C:\Users\MOHAMMAD\OneDrive - AL-Hussien bin Abdullah Technical University\Desktop\htu\third year\second semister\Deep Learning\DL-final\final final\Final_Results\best_models_and_plots"
# old weights from a previous run, used for testing.
#WEIGHTS_DIR = r"C:\Users\MOHAMMAD\OneDrive - AL-Hussien bin Abdullah Technical University\Desktop\htu\third year\second semister\Deep Learning\DL-final\final final\old_results\best_models_and_plots"
NUM_CLASSES = 26
IMG_SIZE = 224

#Reconstructing class names to perfectly match the notebook index [0-25]
unique_classes = [
    'apple_fuji','apple_golden','apple_granny','apple_ligol','apple_red_delicious','apple_sparatan',
    'banana_mini','banana_yellow','cabbage_broccoli','cabbage_cauliflower','cabbage_peking','cabbage_white',
    'grape_black','grape_green','grape_pink','pepper_chili','pepper_sweet_elonged','pepper_sweet_green','pepper_sweet_red','pepper_sweet_yellow',
    'tomato_bull_heart','tomato_cherry_red','tomato_cherry_yellow','tomato_pink','tomato_slivka','tomato_yellow'
]

if 'scan_history' not in st.session_state:
  st.session_state.scan_history = []

#Model Initialization Factory
@st.cache_resource 
def load_model_instance(arch_name):
  if arch_name == "ConvNeXt":
    model = models.convnext_tiny(weights = None)
    in_features = model.classifier[2].in_features
    model.classifier[2] = torch.nn.Linear(in_features, NUM_CLASSES)
    file_name = "Mohammad_AL-Mhairat_Best_ConvNeXt.pth"
  elif arch_name == "ViT":
    model = models.vit_b_16(weights = None)
    in_features = model.heads.head.in_features
    model.heads.head = torch.nn.Linear(in_features, NUM_CLASSES)
    file_name = "Mohammad_AL-Mhairat_Best_ViT.pth"
  elif arch_name == "EfficientNet-V2":
    model = models.efficientnet_v2_s(weights = None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, NUM_CLASSES)
    file_name = "Mohammad_AL-Mhairat_Best_EfficientNet-V2.pth"
  elif arch_name == "MobileNetV3":
    model = models.mobilenet_v3_large(weights = None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = torch.nn.Linear(in_features, NUM_CLASSES)
    file_name = "Mohammad_AL-Mhairat_Best_MobileNetV3.pth"

  path = os.path.join(WEIGHTS_DIR,file_name)
  model.load_state_dict(torch.load(path, map_location = torch.device('cpu')))
  model.eval()
  return model

#Building the visual UI structure
st.title("PackEat Autonomous Retail Checkout System")
st.markdown("---")
st.sidebar.header("Deployment Controls")
selected_arch = st.sidebar.selectbox("Choose Model Architecture Backbone:",["EfficientNet-V2","ConvNeXt","ViT","MobileNetV3"])

# Image upload field on web page
uploaded_file = st.file_uploader("Scan Produce Item (Uploaded Image)...", type = ["jpg","jpeg","png"])

if uploaded_file is not None:
  image = Image.open(uploaded_file).convert('RGB')
  st.image(image, caption = "Scanned Item Viewpoint", width = 350)

  # Running pipeline transformations to match the training specs
  imagenet_mean = [0.485,0.456,0.406]
  imagenet_std = [0.229,0.224,0.225]
  eval_transforms = transforms.Compose([
      transforms.Resize((IMG_SIZE,IMG_SIZE)),
      transforms.ToTensor(),
      transforms.Normalize(mean = imagenet_mean, std =imagenet_std )
  ])
  input_tensor = eval_transforms(image).unsqueeze(0)
  run_prediction = st.button("Scan Item & Predict", type = "primary")
  
  if run_prediction:
    with st.spinner(f"Processing image features using {selected_arch}..."):
      try:
        active_model = load_model_instance(selected_arch)
        with torch.no_grad():
          logits = active_model(input_tensor)
          probs = torch.nn.functional.softmax(logits, dim = 1)
          confidence, pred_idx = torch.max(probs , 1)
          
        pred_class = unique_classes[pred_idx.item()].replace('_',' ').upper()
        confidence_score = f"{confidence.item() * 100:.2f}%"
        st.session_state.scan_history.append({
          "image":image,
          "backbone": selected_arch,
          "class": pred_class,
          "confidence": confidence_score
        })
        st.toast(f"Successfully process item scan: {pred_class}!", icon = "✅")

      except Exception as e:
        st.error(f"Error loading model weights. Please verify path routing.")
        
# Persistent output rendering display
if st.session_state.scan_history:
  st.markdown("---")
  st.subheader("Session Scan Receipt Log (Scroll to see history)")
  
  for idx, scan in enumerate(reversed(st.session_state.scan_history)):
    with st.container():
      col1,col2 = st.columns([1,2])
      with col1:
        st.image(scan["image"], width = 130)
      with col2:
        st.markdown(f"**Item Type:** '{scan['class']}'")
        st.markdown(f"**Confidence Rate:** '{scan['confidence']}'")
        st.markdown(f"Scanned using backbone: {scan['backbone']}")
      st.markdown("---")
