import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.preprocess import preprocess_data


def scale_features():
    # laduje i preprocesuje
    X_train, X_test, y_train = preprocess_data()

    # skalowanie test i train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    #przywracanie dataframe
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

    '''
    print(f"shape skalowanego train: {X_train_scaled.shape}")
    print(f"shape skalowanego test: {X_test_scaled.shape}")
    print(f"shape of targett: {y_train.shape}")
    '''

    return X_train_scaled, X_test_scaled, y_train

if __name__ == "__main__":
    scale_features()
