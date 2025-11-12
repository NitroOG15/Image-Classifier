# OpenCV Image Classification (HOG + SVM)

## 📘 Overview
This project performs **image classification** using classical Computer Vision techniques:
- Feature extraction using **HOG (Histogram of Oriented Gradients)**.
- Classification using **Linear SVM** from scikit-learn.
- Dataset structured by folders (`dataset/train/class_name/`).

The project demonstrates OpenCV-based image analysis and GitHub project version control.

---

## 🧠 Features
- Uses OpenCV for feature extraction
- Uses Scikit-learn for training SVM models
- Saves trained model in `.joblib` format
- Includes prediction script for single-image inference
- Excludes dataset from GitHub using `.gitignore`

---

## 🗂️ Project Structure
opencv-image-classifier/
├── dataset/
│ ├── train/
│ │ ├── class1/ # streets
│ │ ├── class2/ # sea
│ │ ├── class3/ # mountain
│ │ ├── class4/ # glacier
│ │ ├── class5/ # forest
│ │ └── class6/ # buildings
├── train_hog_svm_cv.py
├── predict_hog_svm.py
├── requirements.txt
├── .gitignore
├── README.md
└── models/
