
# Sign Language Translator Project

This project is a deep learning-based system designed to recognize and interpret sign language alphabets from real-time webcam input. It uses a custom-trained Convolutional Neural Network (CNN) model to classify hand gestures into alphabets or words.

---

## 📁 Project Structure

```
Sign Language Translator Project/
│
├── capture.py               # Script to capture images from webcam for dataset creation
├── train.py                 # Trains the CNN model using the dataset
├── custom_sign_model.h5     # Pre-trained model file
├── final.py                 # Main script to run real-time prediction using webcam
├── letters.py               # Helper for single letter recognition logic
├── words.py                 # Helper for word recognition
├── sentences.py             # Helper for sentence construction from detected signs
├── labels.txt               # Label mappings (index to letter)
├── requirements.txt         # Python dependencies
└── data/                    # Folder containing image dataset
    └── A/                   # Subfolder for letter 'A' images (extendable for B-Z)
        └── A_0.jpg, A_1.jpg, ..., A_XXX.jpg
```

---

## ⚙️ How to Set Up

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model (Optional if `custom_sign_model.h5` is already present):**
   ```bash
   python train.py
   ```

3. **Run real-time prediction:**
   ```bash
   python final.py
   ```

4. **(Optional) Capture new dataset images:**
   ```bash
   python capture.py
   ```

---

## 📌 Script Details

- `capture.py`: Captures webcam images and saves them into `/data/` folders for training. Modify it to capture for different letters (A-Z).
- `train.py`: Trains a CNN on the collected images. Outputs the model as `custom_sign_model.h5`.
- `final.py`: Launches webcam, predicts hand gestures in real-time, and maps them to letters/words using the trained model.
- `letters.py`, `words.py`, `sentences.py`: Utilities for recognizing and combining detected characters into coherent text.

---

## 📦 Dataset

- Located in `project3/data/`
- Current data supports letter 'A'. To expand, create folders `B/`, `C/`, ... and use `capture.py` to populate.

---

## 🧠 Model

- `custom_sign_model.h5` is the trained model.
- Model architecture is defined within `train.py`.
- If retraining, ensure you have enough images per class.

---

## ✅ Dependencies

Install using:
```bash
pip install -r requirements.txt
```

Typical requirements (may include):
- `tensorflow`
- `opencv-python`
- `numpy`
- `matplotlib`

---

## 📝 Notes

- Adjust `capture.py` to save images into desired class folders.
- Labels should match folder names (A-Z), and update `labels.txt` accordingly.
- Make sure webcam access is permitted for live capture.

---

## 📧 Contact

For queries or support, contact the project maintainer or developer team.
