import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
import os
import gdown

MODEL_PATH = "cat_dogs_model.keras"


URL = "https://drive.google.com/file/d/1lAUU6vPAVw-IMgUyA3XqzceCrPIBL_zJ/view?usp=drive_link"

# Download model if not exists
if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    gdown.download(URL, MODEL_PATH, quiet=False)


# ── Page Config ─────────────────────────────────────────────
st.set_page_config(
    page_title='Cats vs Dogs Classifier',
    page_icon='🐾',
    layout='centered',
    initial_sidebar_state='collapsed'
)

# ── Custom CSS ──────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background & font */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Title styling */
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        color: white;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        text-align: center;
        color: rgba(255,255,255,0.9);
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Card container */
    .card {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,0.2);
        margin: 1rem 0;
    }
    
    /* Upload area styling */
    .uploadedFile {
        border: 2px dashed #667eea !important;
        border-radius: 15px !important;
        background: rgba(102, 126, 234, 0.05) !important;
    }
    
    /* Result badge */
    .result-badge {
        display: inline-block;
        padding: 0.75rem 2rem;
        border-radius: 50px;
        font-size: 1.5rem;
        font-weight: 700;
        color: white;
        text-align: center;
        width: 100%;
        margin: 1rem 0;
    }
    
    .cat-badge {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    }
    
    .dog-badge {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    }
    
    /* Confidence bar container */
    .confidence-container {
        background: #f0f2f6;
        border-radius: 15px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    
    /* Score pills */
    .score-pill {
        display: inline-flex;
        align-items: center;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        margin: 0.25rem;
    }
    
    .score-cat {
        background: #ffe0e6;
        color: #c41e3a;
    }
    
    .score-dog {
        background: #e0f2fe;
        color: #0369a1;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: rgba(255,255,255,0.7);
        font-size: 0.85rem;
        margin-top: 2rem;
    }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()
    model_ready = True
except Exception as e:
    model_ready = False
    model_error = str(e)

# ── Header ────────────────────────────────────────────────────
st.markdown('<div class="main-title">🐱 Cats vs Dogs 🐶</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Image Classification</div>', unsafe_allow_html=True)

# ── Main Card ─────────────────────────────────────────────────
st.markdown('<div class="card">', unsafe_allow_html=True)

if not model_ready:
    st.error(f"⚠️ Failed to load model: {model_error}")
    st.info("Make sure `cat_dogs_model.keras` is in the same folder as this script.")
    st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

# Class names & emojis
CLASS_EMOJIS = {'cats': '🐱', 'dogs': '🐶'}
class_names = ['cats', 'dogs']

# ── File Uploader ─────────────────────────────────────────────
uploaded_file = st.file_uploader(
    '📤 Drag and drop an image here',
    type=['jpg', 'jpeg', 'png', 'webp'],
    help='Supported formats: JPG, JPEG, PNG, WEBP'
)

if uploaded_file is not None:
    # ── Image Processing ──────────────────────────────────────
    image = Image.open(uploaded_file)
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Display uploaded image with nice caption
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.image(
            image, 
            caption=f'📷 {uploaded_file.name} ({image.size[0]}×{image.size[1]}px)',
            use_container_width=True
        )
    
    # ── Preprocessing ─────────────────────────────────────────
    with st.spinner('🔮 Analyzing image with AI...'):
        img = image.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Prediction
        prediction = model.predict(img_array, verbose=0)
        predicted_class = class_names[np.argmax(prediction)]
        confidence = float(np.max(prediction)) * 100
        other_score = float(prediction[0][1 - np.argmax(prediction)]) * 100
    
    # ── Results ───────────────────────────────────────────────
    st.divider()
    
    # Result badge
    badge_class = 'cat-badge' if predicted_class == 'cats' else 'dog-badge'
    emoji = CLASS_EMOJIS[predicted_class]
    st.markdown(
        f'<div class="result-badge {badge_class}">'
        f'{emoji} It\'s a {predicted_class.upper()}! {emoji}'
        f'</div>',
        unsafe_allow_html=True
    )
    
    # Confidence display
    st.markdown('<div class="confidence-container">', unsafe_allow_html=True)
    
    st.subheader(f'🎯 Confidence: {confidence:.1f}%')
    
    # Animated progress bar
    st.progress(confidence / 100)
    
    # Score pills
    cat_score = confidence if predicted_class == 'cats' else other_score
    dog_score = confidence if predicted_class == 'dogs' else other_score
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f'<div class="score-pill score-cat">🐱 Cat: {cat_score:.1f}%</div>',
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f'<div class="score-pill score-dog">🐶 Dog: {dog_score:.1f}%</div>',
            unsafe_allow_html=True
        )
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ── Raw Data (Expandable) ───────────────────────────────
    with st.expander('🔬 View Raw Prediction Data'):
        st.json({
            'predicted_class': predicted_class,
            'confidence': f'{confidence:.4f}%',
            'raw_scores': {
                'cats': float(prediction[0][0]),
                'dogs': float(prediction[0][1])
            },
            'image_size': f'{image.size[0]}×{image.size[1]}',
            'model_input': '224×224×3'
        })
        
        # Fixed Bar chart of scores with separate colors
        scores_df = pd.DataFrame({
            'Class': ['🐱 Cat', '🐶 Dog'],
            'Probability': [float(prediction[0][0]), float(prediction[0][1])],
            'Color': ['#f5576c', '#4facfe']
        })
        st.bar_chart(
            scores_df.set_index('Class'), 
            y='Probability', 
            color='Color'
        )

else:
    # Empty state
    st.info('👆 Upload a cat or dog image to get started!')
    
    # Example placeholder
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <div style="font-size: 4rem; margin-bottom: 1rem;">📸</div>
        <p>Supported formats: <b>JPG, JPEG, PNG, WEBP</b></p>
        <p>Recommended size: <b>224×224px or larger</b></p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────
st.markdown(
    '<div class="footer">'
    'Built with ❤️ using TensorFlow & Streamlit | Model: CNN Image Classifier'
    '</div>',
    unsafe_allow_html=True
)