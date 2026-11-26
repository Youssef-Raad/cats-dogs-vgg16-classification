# 🐱🐶 Cats vs. Dogs Image Classification with VGG16

A binary image classification project built with **TensorFlow** and **Keras** using transfer learning with a pretrained **VGG16** backbone to distinguish between images of cats and dogs.

## 📌 Overview

This project leverages a frozen `VGG16` convolutional base (pretrained on ImageNet) paired with a custom dense classification head to classify `224x224` RGB images into two categories (`cats` and `dogs`).

## 📂 Dataset

* **Source:** Downloaded programmatically via `kagglehub` (`tongpython/cat-and-dog` / cats vs. dogs image dataset).
* **Structure:** Organized into `train/` and `test/` directories with `cats/` and `dogs/` subfolders.
* **Split Sizes:**
  * 🏋️ **Training set:** 557 images (with `rescale=1.0/255.0` and `horizontal_flip=True`)
  * 🧪 **Test set:** 140 images (`70` cats, `70` dogs, rescaled by `1.0/255.0` with `shuffle=False`)

## 🧠 Model Architecture & Training

* **Base Model:** `VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))` with all convolutional layers frozen (`trainable = False`).
* **Custom Classification Head:**
  * `Flatten()`
  * `Dense(128, activation="relu")` + `BatchNormalization()` + `Dropout(0.5)`
  * `Dense(64, activation="relu")` + `BatchNormalization()` + `Dropout(0.3)`
  * `Dense(1, activation="sigmoid")`
* **Parameters:**
  * **Total parameters:** 17,935,169
  * **Trainable parameters:** 3,220,097
  * **Non-trainable parameters:** 14,715,072
* **Training Configuration:**
  * ⚙️ **Optimizer:** `Adam(learning_rate=1e-4)`
  * 📉 **Loss Function:** `binary_crossentropy`
  * 📦 **Batch Size:** `32`
  * 🔁 **Epochs:** `7` (reaching `86.00%` training accuracy)

## 📊 Evaluation Results

Evaluated on the 140-image test set:

* 📉 **Test Loss:** `0.4035`
* 🎯 **Test Accuracy:** `80.00%`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **🐱 cats** | 0.80 | 0.80 | 0.80 | 70 |
| **🐶 dogs** | 0.80 | 0.80 | 0.80 | 70 |
| **✅ Accuracy** | | | **0.80** | **140** |

The notebook also includes:
* 🟦 A Seaborn confusion matrix heatmap comparing true vs. predicted labels.
* 🖼️ A single-sample visual prediction plot displaying the predicted class and confidence score.

## 🛠️ Tech Stack

* **Language:** Python 🐍
* **Deep Learning:** TensorFlow / Keras (`VGG16`, `ImageDataGenerator`) 🤖
* **Data & Evaluation:** NumPy, Scikit-learn (`confusion_matrix`, `classification_report`) 📐
* **Visualization:** Matplotlib, Seaborn 📈
* **Dataset Access:** `kagglehub` 📥

## 🚀 How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Youssef-Raad/cats-dogs-vgg16-classification.git
   cd cats-dogs-vgg16-classification
   ```

2. **Install the required dependencies:**
   ```bash
   pip install tensorflow kagglehub scikit-learn matplotlib seaborn
   ```

3. **Run the notebook:**
   Open the Jupyter Notebook and execute the cells sequentially to download the dataset, train the model, and reproduce the evaluation metrics and visualizations.