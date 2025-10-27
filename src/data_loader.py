import pandas as pd
from pathlib import Path

def load_data(data_dir: str = "data/raw"):
    data_path = Path(data_dir)
    train_path = data_path / "train.csv"
    test_path = data_path / "test.csv"

    if not train_path.exists() or not test_path.exists():
        print ("plik nie znaleziony, please please please wsadź train.csv i test.csv do data/raw/")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    #print(f"shape of train: {train_df.shape}")
    #print(f"shape of testt: {test_df.shape}")
    #print(f"kolumny: {train_df.columns[:10]} ...")  # pierwsze 10 kolumn
    #print(f"target 'SalePrice' sample:\n{train_df['SalePrice'].head()}")

    return train_df, test_df

if __name__ == "__main__":
    load_data()
