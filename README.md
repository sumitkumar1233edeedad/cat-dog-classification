# 🐾 Cats vs Dogs Image Classifier

An AI-powered web application built using **Streamlit** and **TensorFlow** that classifies uploaded images as either **Cat 🐱** or **Dog 🐶** with high confidence and an elegant modern UI.

---

## 📸 Preview

A stylish **glassmorphism-inspired interface** with:
- Gradient backgrounds
- Animated hover effects
- Confidence indicators
- Probability charts
- Raw AI prediction analytics

---

## 🚀 Features

### ✨ Modern Glassmorphism UI
- Beautiful responsive design
- Soft blur cards & gradients
- Smooth hover animations
- Mobile-friendly layout

### 🧠 AI-Powered Classification
- Real-time image prediction
- TensorFlow deep learning model
- Fast cached inference system

### 📊 Rich Visual Analytics
- Confidence percentage badges
- Probability progress bars
- Interactive charts
- Color-coded predictions:
  - 🩷 Pink → Cats
  - 💙 Blue → Dogs

### 🔍 Advanced Metadata Insights
Expandable JSON analytics containing:
- Raw prediction scores
- Image dimensions
- Tensor shapes
- Probability distribution

---

# 🛠️ Installation & Setup

Follow these steps to run the project locally.

---

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/sumit/project-work/-Cats-vs-Dogs-Image-Classification.git

cd -Cats-vs-Dogs-Image-Classification
```

---
 
---

## 3️⃣ Install Dependencies

Install all required Python packages:

```bash
pip install streamlit tensorflow numpy pillow pandas
```

---

## 4️⃣ Add Your Trained Model

Place your trained TensorFlow/Keras model file inside the project root directory.

### 📁 Project Structure

```plaintext
-Cats-vs-Dogs-Image-Classification/
│
├── app.py
├── cat_dogs_model.keras
├── README.md
└── requirements.txt
```

---

## 5️⃣ Run the Streamlit App

```bash
streamlit run app.py
```

After running, Streamlit will automatically open in your browser.

---

# 🧠 How It Works

The application follows a clean AI inference pipeline:

1. User uploads an image
2. Image is resized to `(224 × 224)`
3. Pixel values normalized from `[0-255]` → `[0.0-1.0]`
4. TensorFlow model predicts probabilities
5. Results displayed with charts & analytics

---

# ⚙️ Core Application Architecture

## 🎨 UI & Theme Engine
- Custom CSS injection
- Glassmorphism card design
- Gradient backgrounds
- Responsive layout handling

---

## ⚡ TensorFlow Resource Caching

The model is cached using:

```python
@st.cache_resource
```

This prevents model reloads during Streamlit reruns and significantly improves performance.

---

## 🖼️ Image Processing Pipeline

Supported formats:
- `.jpg`
- `.png`
- `.webp`

The pipeline:
- Converts grayscale/RGBA → RGB
- Resizes image
- Converts to NumPy tensor
- Normalizes values
- Expands dimensions for prediction

---

## 🛡️ Error Handling

The application gracefully handles:
- Missing model files
- Invalid image uploads
- Tensor shape mismatches
- TensorFlow runtime errors

---

# 📊 Analytics Visualization

Prediction scores are dynamically visualized using Pandas + Streamlit charts.

## Example Chart Logic

```python
scores_df = pd.DataFrame({
    'Class': ['🐱 Cat', '🐶 Dog'],
    'Probability': [
        float(prediction[0][0]),
        float(prediction[0][1])
    ],
    'Color': ['#f5576c', '#4facfe']
})

st.bar_chart(
    scores_df.set_index('Class'),
    y='Probability',
    color='Color'
)
```

---

# 📦 Dependencies

| Package | Purpose |
|---|---|
| TensorFlow | Deep learning inference |
| Streamlit | Web application framework |
| NumPy | Numerical tensor operations |
| Pillow | Image processing |
| Pandas | Data visualization & charts |

---

# 🧾 Requirements

- Python **3.9 – 3.12**
- TensorFlow
- Streamlit

---

# 📌 Example Usage

1. Launch the app
2. Upload a cat or dog image
3. Wait for prediction
4. View:
   - Predicted class
   - Confidence score
   - Probability chart
   - Raw AI metadata

---

# 🌟 Future Improvements

- Multi-class animal classification
- Drag & drop uploads
- Dark/light mode switch
- Webcam live prediction
- Deployment on Streamlit Cloud

---

# 🤝 Contributing

Contributions are welcome!

Feel free to:
- Fork the repository
- Create new features
- Improve UI/UX
- Optimize the model

---

# 📄 License

This project is licensed under the **MIT License**.

---

# 👨‍💻 Author

Developed with ❤️ using:
- **TensorFlow**
- **Streamlit**
- **Python**

---

# ⭐ Support

If you like this project:

⭐ Star the repository  
🍴 Fork the project  
🧠 Share with others

---