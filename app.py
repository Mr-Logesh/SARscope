import streamlit as st
import torch
import torchvision
from torchvision.models.segmentation import deeplabv3_resnet50
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import io

st.set_page_config(layout="wide")

def mask_white_regions(image, threshold=200):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)
    clean_image = cv2.bitwise_and(image, image, mask=mask_inv)
    return clean_image

class_colors = {
    0: (25, 25, 112),
    1: (160, 82, 45),
    2: (207, 52, 118),
    3: (60, 179, 113),
    4: (135, 206, 235),
    5: (169, 169, 169)
}

class_names = {
    0: 'Building',
    1: 'Land',
    2: 'Road',
    3: 'Vegetation',
    4: 'Water',
    5: 'Unlabeled'
}

def get_model(num_classes=6):
    model = deeplabv3_resnet50(pretrained=False)
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=(1, 1))
    model.aux_classifier = None
    return model

@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = get_model()
    try:
        state_dict = torch.load('best_model.pth', map_location=device)
        model.load_state_dict(state_dict, strict=False)
        model.eval()
    except FileNotFoundError:
        st.error("Model file 'best_model.pth' not found.")
    return model, device

def prepare_image(image):
    transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    image_np = np.array(image)
    transformed = transform(image=image_np)
    return transformed['image'].unsqueeze(0)

def colorize_mask(mask):
    color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_idx, color in class_colors.items():
        color_mask[mask == class_idx] = color
    return color_mask

# --- Login Section ---
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "admin123":
            st.session_state.logged_in = True
            st.success("Login successful! Welcome.")
            st.rerun()  # Use experimental_rerun
        else:
            st.error("Incorrect username or password.")

else:
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.experimental_rerun()  # Use experimental_rerun to trigger a re-run on logout

    st.sidebar.markdown("## Satellite Image Segmentation & Change Detection 🛠️")
    st.sidebar.markdown("""
        ### Features:
        - **Semantic Segmentation**
        - **Pixel-wise Change Detection (Red Highlighted)**
        - **Automatic Masking of Text/Arrows**
        - **Downloadable Reports & Maps**
    """)

    model, device = load_model()

    st.title("Satellite Image Analysis")

    tab1, tab2 = st.tabs(["📌 Semantic Segmentation", "🔍 Change Detection"])

    with tab1:
        uploaded_file = st.file_uploader("Choose a satellite image", type=['jpg', 'png', 'jpeg'])
        if uploaded_file:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image", use_container_width=True)
            input_tensor = prepare_image(image)

            with torch.no_grad():
                output = model(input_tensor)['out']
                predictions = torch.argmax(output, dim=1).squeeze().cpu().numpy()

            color_mask = colorize_mask(predictions)

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Segmentation Mask")
                st.image(color_mask, use_container_width=True)

            with col2:
                unique, counts = np.unique(predictions, return_counts=True)
                class_dist = dict(zip(unique, counts))
                class_labels = [class_names.get(k, str(k)) for k in class_dist.keys()]
                class_percentages = [v / predictions.size * 100 for v in class_dist.values()]
                df = pd.DataFrame({'Class': class_labels, 'Percentage': class_percentages})
                st.subheader("Class Distribution")
                st.bar_chart(df.set_index('Class')['Percentage'])

    with tab2:
        uploaded_before = st.file_uploader("Upload 'Before' Image", type=['jpg', 'png', 'jpeg'])
        uploaded_after = st.file_uploader("Upload 'After' Image", type=['jpg', 'png', 'jpeg'])
        sensitivity = st.slider("Detection Sensitivity (lower = more sensitive)", 5, 50, 15)

        if uploaded_before and uploaded_after:
            image_before = np.array(Image.open(uploaded_before).convert('RGB'))
            image_after = np.array(Image.open(uploaded_after).convert('RGB'))

            image_after = cv2.resize(image_after, (image_before.shape[1], image_before.shape[0]))

            image_before_clean = mask_white_regions(image_before)
            image_after_clean = mask_white_regions(image_after)

            gray_before = cv2.cvtColor(image_before_clean, cv2.COLOR_RGB2GRAY)
            gray_after = cv2.cvtColor(image_after_clean, cv2.COLOR_RGB2GRAY)

            diff = cv2.absdiff(gray_before, gray_after)

            _, diff_mask = cv2.threshold(diff, sensitivity, 255, cv2.THRESH_BINARY)

            change_highlight = np.copy(image_after)
            change_highlight[diff_mask > 0] = [255, 0, 0]

            st.subheader("Detected Changes (Red Highlight)")
            st.image(change_highlight, use_container_width=True)

            total_pixels = diff_mask.size
            changed_pixels = np.sum(diff_mask > 0)
            unchanged_pixels = total_pixels - changed_pixels
            change_percentage = (changed_pixels / total_pixels) * 100
            unchanged_percentage = (unchanged_pixels / total_pixels) * 100

            # Display change detection summary table
            change_data = {
                'Area': ['Changed Pixels', 'Unchanged Pixels'],
                'Pixel Count': [changed_pixels, unchanged_pixels],
                'Percentage': [change_percentage, unchanged_percentage]
            }

            change_df = pd.DataFrame(change_data)
            st.subheader("Change Detection Summary")
            st.table(change_df)

            # Display bar chart of changed vs unchanged pixels
            st.subheader("Change vs Unchanged Pixel Distribution")
            st.bar_chart(change_df.set_index('Area')['Percentage'])

            st.success(f"Detected Change Area: {change_percentage:.2f}%")

            st.subheader("📅 Download Change Map")
            change_mask_img = Image.fromarray(change_highlight)
            buf = io.BytesIO()
            change_mask_img.save(buf, format="PNG")
            byte_im = buf.getvalue()
            st.download_button("Download Change Map Image", byte_im, file_name="change_map.png", mime="image/png")
