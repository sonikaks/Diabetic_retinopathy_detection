# Diabetic Retinopathy Detection 👁️

An AI-powered web application that detects Diabetic Retinopathy from retinal fundus images using Deep Learning.

Built with **EfficientNetB0** + **Streamlit** for early detection and screening of diabetic eye disease.

---

## 🚀 Live Demo

Run the app locally and upload a retinal image to get instant prediction.

## 🧠 How It Works

1. User uploads a retinal fundus image
2. Image is preprocessed and resized
3. EfficientNetB0 model predicts the severity
4. Result is displayed with confidence score

## 📊 Model Performance

- **Architecture:** EfficientNetB0 (Transfer Learning)
- **Dataset:** Messidor Dataset
- **Classes:** 5 Stages
    - 0 - No DR
    - 1 - Mild
    - 2 - Moderate
    - 3 - Severe
    - 4 - Proliferative DR

## 📁 Project Structure

Diabetic_retinopathy_detection/
├── app.py                 # Streamlit web app
├── train.py               # Model training script
├── split_dataset.py       # Dataset splitting script
├── requirements.txt       # Dependencies
├── Figure_1.png           # Training results
└── README.md

## ⚙️ Installation

1. Clone the repository
```bash
git clone https://github.com/sonikaks/Diabetic_retinopathy_detection.git
cd Diabetic_retinopathy_detection