from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

def build_model():
    """
    Build a Multilayer Perceptron model for Iris classification.
    
    Returns:
        tensorflow.keras.Model: Compiled Keras model
    """
    model = Sequential([
        Input(shape=(4,)),
        Dense(16, activation='relu'),
        Dense(8, activation='relu'),
        Dense(3, activation='softmax')
    ])
    return model
