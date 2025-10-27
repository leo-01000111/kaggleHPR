import torch
from pathlib import Path
import sys
import pandas as pd
import numpy as np


sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.scale_features import scale_features


def to_tensors(save=True):
    X_train_scaled, X_test_scaled, y_train = scale_features()#wgrywa przeskalowane

    X_train_tensor = torch.tensor(X_train_scaled.values, dtype=torch.float32)#tensory pytorch z danych
    X_test_tensor = torch.tensor(X_test_scaled.values, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)

    if save: #zawsze, bo o to wlasnie chodzi
        processed_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
        processed_dir.mkdir(parents=True, exist_ok=True)

        torch.save(X_train_tensor, processed_dir / "data_X_train_totensor.pt")#zapisywanie tensorow
        torch.save(X_test_tensor, processed_dir / "data_X_test_totensor.pt")
        torch.save(y_train_tensor, processed_dir / "data_y_train_totensor.pt")

    return X_train_tensor, X_test_tensor, y_train_tensor

if __name__ == "__main__":
    to_tensors()
