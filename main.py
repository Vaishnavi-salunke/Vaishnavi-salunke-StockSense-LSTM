import json
import matplotlib.pyplot as plt

from Core.data_loader import DataLoader
from Core.model import LSTMModel


def plot_results(predicted, actual):
    plt.figure(figsize=(10, 5))
    plt.plot(actual, label="Actual")
    plt.plot(predicted, label="Predicted")
    plt.legend()
    plt.show()


def main():
    # Load config
    with open("config.json", "r") as file:
        config = json.load(file)

    # Load data
    data = DataLoader(config)
    x_train, y_train = data.get_train_data()
    x_test, y_test = data.get_test_data()

    # Build model
    model = LSTMModel(config)
    model.build_model()

    # Train model
    print("Training model...")
    model.train(x_train, y_train)

    # Predict
    print("Predicting...")
    predictions = model.predict(x_test)

    # Plot results
    plot_results(predictions.flatten(), y_test)


if __name__ == "__main__":
    main()