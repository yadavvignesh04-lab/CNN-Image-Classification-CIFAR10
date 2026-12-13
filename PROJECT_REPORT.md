# Project Report: Build a Convolutional Neural Network for Image Classification

## 1. Aim
To design, train and evaluate a Convolutional Neural Network (CNN) that classifies images into one of ten categories using a public image dataset.

## 2. Dataset
CIFAR-10 is used. It contains 60,000 colour images of size 32 x 32 pixels, divided into ten classes. The standard split contains 50,000 training images and 10,000 test images. A portion of the training set is held out for validation.

## 3. Tools and Technologies
- Python
- TensorFlow and Keras
- NumPy
- Scikit-learn
- Matplotlib and Seaborn

## 4. Methodology
1. Load CIFAR-10 using the Keras dataset utility.
2. Normalize pixel values from the 0–255 range to the 0–1 range.
3. Split training data into training and validation subsets.
4. Apply random horizontal flipping, rotation and zoom as data augmentation.
5. Build a CNN with three convolutional and pooling blocks.
6. Use batch normalization and dropout to help reduce overfitting.
7. Train for up to 20 epochs with early stopping based on validation loss.
8. Evaluate the best model on the separate test set.
9. Generate a classification report and confusion matrix.

## 5. CNN Architecture
- Input: 32 x 32 x 3 RGB image
- Block 1: Conv2D (32 filters) → Batch Normalization → ReLU → Max Pooling
- Block 2: Conv2D (64 filters) → Batch Normalization → ReLU → Max Pooling
- Block 3: Conv2D (128 filters) → Batch Normalization → ReLU → Max Pooling
- Flatten
- Dense (128 neurons, ReLU)
- Dropout (0.40)
- Output: Dense (10 neurons, Softmax)

## 6. Training Configuration
- Optimizer: Adam
- Loss: Sparse categorical cross-entropy
- Batch size: 64
- Maximum epochs: 20
- Early stopping: monitors validation loss, patience of 4 epochs, restores best weights
- Learning-rate reduction: factor 0.5 when validation loss stops improving

## 7. Evaluation
The script calculates test accuracy and produces per-class precision, recall and F1-score, along with a confusion matrix. Run `python train.py` to generate the actual results in the `outputs` folder. Insert the generated values and figures here after execution.

## 8. Real-World Applications
Image classification is used in manufacturing quality inspection, medical image analysis, traffic and vehicle recognition, agriculture and visual product categorization. Real deployments require domain-specific datasets, careful validation and human oversight in high-stakes settings.

## 9. Conclusion
This project demonstrates an end-to-end image classification workflow, including dataset preparation, CNN design, augmentation, regularization, early stopping and model evaluation. The trained model and generated evaluation artefacts can be used for further experimentation.

## 10. How to Execute
Install dependencies using `pip install -r requirements.txt`, then run `python train.py`. Refer to README.md for detailed setup instructions.
