from tensorflow.keras.optimizers import SGD
from preprocess import load_and_preprocess
from model import build_model

def main():
    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess("data/IRIS.csv")

    # Build model
    model = build_model()
    model.compile(
        optimizer=SGD(learning_rate=0.01),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train model
    print("Training model...")
    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=10,
        validation_split=0.1,
        verbose=1
    )

    # Evaluate model
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")

    return model, history

if __name__ == "__main__":
    model, history = main()
