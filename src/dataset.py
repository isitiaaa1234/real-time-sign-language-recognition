import torch
from torch.utils.data import Dataset
import numpy as np
from sklearn.preprocessing import LabelEncoder

class SignDataset(Dataset):
    def __init__(self, file):
        data = np.load(file, allow_pickle=True)
        self.X = data["X"]

        le = LabelEncoder()
        self.y = le.fit_transform(data["y"])
        self.num_classes = len(set(self.y))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long)
        )