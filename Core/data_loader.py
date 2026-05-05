import numpy as np
import pandas as pd


class DataLoader:
    def __init__(self, config):
        # Load config
        self.filename = config["data"]["filename"]
        self.columns = config["data"]["columns"]
        self.seq_len = config["data"]["sequence_length"]
        self.split_ratio = config["data"]["train_test_split"]

        # Load dataset
        self.dataframe = pd.read_csv(self.filename)

        # Select required columns
        self.dataframe = self.dataframe[self.columns]

        # Convert to numpy
        self.data = self.dataframe.values
        
        # Normalize data
        self.data = (self.data - self.data.min(axis=0)) / (self.data.max(axis=0) - self.data.min(axis=0))

        # Split data
        split_index = int(len(self.data) * self.split_ratio)
        self.train_data = self.data[:split_index]
        self.test_data = self.data[split_index:]

    def create_sequences(self, data):
        x = []
        y = []

        for i in range(len(data) - self.seq_len):
            x.append(data[i:i + self.seq_len])
            y.append(data[i + self.seq_len][0])  # Predict Close price

        return np.array(x), np.array(y)

    def get_train_data(self):
        return self.create_sequences(self.train_data)

    def get_test_data(self):
        return self.create_sequences(self.test_data)