# predict_hog_svm.py
import cv2
import numpy as np
from joblib import load
import sys
import os

MODEL_FILE = "models/hog_svm.joblib"
IMG_SIZE = (128,128)

def compute_hog(img_gray):
    winSize = IMG_SIZE
    blockSize = (16,16)
    blockStride = (8,8)
    cellSize = (8,8)
    nbins = 9
    hog = cv2.HOGDescriptor(_winSize=winSize,
                            _blockSize=blockSize,
                            _blockStride=blockStride,
                            _cellSize=cellSize,
                            _nbins=nbins)
    h = hog.compute(img_gray)
    return h.flatten()

def main(image_path):
    if not os.path.exists(MODEL_FILE):
        print("Model not found. Train model first.")
        return
    data = load(MODEL_FILE)
    clf = data["model"]
    label_map = data["label_map"]
    inv_label_map = {v:k for k,v in label_map.items()}
    img = cv2.imread(image_path)
    if img is None:
        print("Unable to read image:", image_path)
        return
    img = cv2.resize(img, IMG_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feat = compute_hog(gray).reshape(1, -1)
    pred = clf.predict(feat)[0]
    print("Predicted class:", inv_label_map[pred])

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict_hog_svm.py <image_path>")
    else:
        main(sys.argv[1])
