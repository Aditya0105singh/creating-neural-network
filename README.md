# Iris Classification using Neural Networks

This project implements a simple Multilayer Perceptron (MLP) using TensorFlow to classify the Iris dataset into three species.

## Dataset
- Classic Iris dataset with 4 numerical features
- Target: 3 flower species (Iris-setosa, Iris-versicolor, Iris-virginica)

## Approach
1. Performed train-test split (80/20)
2. Applied standardization using StandardScaler
3. Built a 3-layer neural network with ReLU activations
4. Used Softmax for multiclass classification
5. Optimized using SGD

## Model Architecture
- Input: 4 features (sepal_length, sepal_width, petal_length, petal_width)
- Hidden Layer 1: 16 neurons (ReLU)
- Hidden Layer 2: 8 neurons (ReLU)
- Output: 3 neurons (Softmax)

## Results
- Validation accuracy reached ~91%
- Model converges steadily with no major overfitting
- Test accuracy: ~93%

## Limitations
- Small dataset (150 samples)
- No hyperparameter tuning
- Simple architecture

## Future Work
- Try Adam optimizer
- Add cross-validation
- Experiment with deeper networks
- Add confusion matrix and classification report

## Installation
```bash
pip install -r requirements.txt
```

## Usage
```bash
cd src
python train.py
```

## Project Structure
```
iris-mlp-classifier/
│
├── data/
│   └── IRIS.csv
│
├── src/
│   ├── preprocess.py    # Data loading and preprocessing
│   ├── model.py         # Model architecture
│   └── train.py         # Training and evaluation
│
├── requirements.txt
├── README.md
└── creating neural network.ipynb   # Original notebook
```
