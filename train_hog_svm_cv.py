# train_hog_svm_cv.py
import os
import cv2
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump
from pathlib import Path

# PARAMETERS
IMG_SIZE = (128, 128)   # must match HOG winSize below
DATA_DIR = "dataset"    # expects dataset/train/<class>/
MODEL_DIR = "models"
MODEL_FILE = os.path.join(MODEL_DIR, "hog_svm.joblib")
K_FOLDS = 5
RANDOM_STATE = 42

def list_image_paths(folder):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    return [str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in exts]

def compute_hog(img_gray):
    winSize = IMG_SIZE
    blockSize = (16, 16)
    blockStride = (8, 8)
    cellSize = (8, 8)
    nbins = 9
    hog = cv2.HOGDescriptor(_winSize=winSize,
                            _blockSize=blockSize,
                            _blockStride=blockStride,
                            _cellSize=cellSize,
                            _nbins=nbins)
    h = hog.compute(img_gray)
    return h.flatten()

def load_all_data():
    X, y = [], []
    train_dir = os.path.join(DATA_DIR, "train")
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"{train_dir} not found. Please place classes under dataset/train/")
    class_dirs = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    if not class_dirs:
        raise ValueError(f"No class folders found in {train_dir}")
    label_map = {cls: i for i, cls in enumerate(class_dirs)}
    print("Classes (label_map):", label_map)
    for cls in class_dirs:
        folder = os.path.join(train_dir, cls)
        for img_path in list_image_paths(folder):
            img = cv2.imread(img_path)
            if img is None:
                print("Warning: cannot read", img_path)
                continue
            img = cv2.resize(img, IMG_SIZE)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            try:
                feat = compute_hog(gray)
            except Exception as e:
                print("HOG compute error for", img_path, e)
                continue
            X.append(feat)
            y.append(label_map[cls])
    X = np.array(X)
    y = np.array(y)
    return X, y, label_map

def main():
    print("Loading data from dataset/train/ ...")
    X, y, label_map = load_all_data()
    n_samples = len(y)
    print(f"Total samples: {n_samples}")
    if n_samples == 0:
        raise ValueError("No training samples found. Check dataset/train/ folders.")
    # Use Stratified K-Fold cross-validation
    print(f"Running Stratified {K_FOLDS}-Fold cross-validation...")
    clf = LinearSVC(max_iter=20000, random_state=RANDOM_STATE)
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(clf, X, y, cv=skf, scoring='accuracy', n_jobs=-1)
    print(f"Cross-validation accuracies: {scores}")
    print(f"Mean CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

    # Train final model on full dataset
    print("Training final model on full dataset...")
    clf.fit(X, y)

    # Optional: print classification report using cross_val_predict (slow) - skipping to keep fast

    # Save model and label map
    os.makedirs(MODEL_DIR, exist_ok=True)
    dump({"model": clf, "label_map": label_map, "img_size": IMG_SIZE}, MODEL_FILE)
    print(f"Saved final model to {MODEL_FILE}")
    print("Done.")

if __name__ == "__main__":
    main()
