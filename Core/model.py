from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


class LSTMModel:
    def __init__(self, config):
        self.model = Sequential()
        self.config = config

    def build_model(self):
        layers = self.config["model"]["layers"]

        for layer in layers:
            if layer["type"] == "lstm":
                self.model.add(LSTM(
                    units=layer["neurons"],
                    return_sequences=layer.get("return_seq", False),
                    input_shape=(layer.get("input_timesteps", None), layer.get("input_dim", None))
                    if "input_timesteps" in layer else None
                ))

            elif layer["type"] == "dropout":
                self.model.add(Dropout(layer["rate"]))

            elif layer["type"] == "dense":
                self.model.add(Dense(
                    units=layer["neurons"],
                    activation=layer["activation"]
                ))

        self.model.compile(
            loss=self.config["model"]["loss"],
            optimizer=self.config["model"]["optimizer"]
        )

    def train(self, x, y):
        self.model.fit(
            x,
            y,
            epochs=self.config["training"]["epochs"],
            batch_size=self.config["training"]["batch_size"]
        )

    def predict(self, x):
        return self.model.predict(x)