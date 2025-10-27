import pandas as pd
from pathlib import Path
import sys

# path add
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.data_loader import load_data

from sklearn.preprocessing import LabelEncoder

def get_column_types(df: pd.DataFrame):
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    if "SalePrice" in numeric_cols:
        numeric_cols.remove("SalePrice")

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    return numeric_cols, categorical_cols

def fill_missing_values(df: pd.DataFrame, numeric_cols, categorical_cols):

    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    df[categorical_cols] = df[categorical_cols].fillna("None")

    return df

def encode_categoricals(train_df, test_df, categorical_cols):
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        combined = pd.concat([train_df[col], test_df[col]], axis=0)
        le.fit(combined)
        train_df[col] = le.transform(train_df[col])
        test_df[col] = le.transform(test_df[col])
        encoders[col] = le
    return train_df, test_df, encoders

def add_engineered_features(df):
    # calkowite pola porchy i decków
    df['TotalPorchSF'] = df['OpenPorchSF'] + df['EnclosedPorch'] + df['3SsnPorch'] + df['ScreenPorch']
    df['TotalDeckSF'] = df['WoodDeckSF'] + df['OpenPorchSF']

    # lazienki
    df['TotalBsmtBath'] = df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath']
    df['TotalHouseBath'] = df['FullBath'] + 0.5 * df['HalfBath'] + df['TotalBsmtBath']

    # starosc
    df['YearsSinceRemodel'] = df['YrSold'] - df['YearRemodAdd']
    df['YearsSinceGarage'] = df['YrSold'] - df['GarageYrBlt']

    # jakosc
    df['OverallScore'] = df['OverallQual'] * df['OverallCond']

    # pole kazdego pokoju
    df['SF_per_Room'] = df['GrLivArea'] / (df['TotRmsAbvGrd'] + 1)  # nie dzielimy przez zero

    # nikt nigdy nie powiedział "basen spoko, ale ja potrzebuje 10m2 a ten ma 9"
    df['HasPool'] = (df['PoolArea'] > 0).astype(int)

    # Interaction features
    df['OverallQual_GrLiv'] = df['OverallQual'] * df['GrLivArea']
    df['OverallScore_LotArea'] = df['OverallScore'] * df['LotArea']

    return df


def preprocess_data():
    train_df, test_df = load_data()
    numeric_cols, categorical_cols = get_column_types(train_df)

    train_df = fill_missing_values(train_df, numeric_cols, categorical_cols)
    test_df = fill_missing_values(test_df, numeric_cols, categorical_cols)

    # dodawanie naszych
    train_df = add_engineered_features(train_df)
    test_df = add_engineered_features(test_df)

    # update kolumn
    numeric_cols, _ = get_column_types(train_df)

    train_df, test_df, encoders = encode_categoricals(train_df, test_df, categorical_cols)

    # oddzielenie wejsc i wyjsc
    y_train = train_df["SalePrice"]
    X_train = train_df.drop(columns=["SalePrice"])

    return X_train, test_df, y_train

if __name__ == "__main__":
    X_train, test_df, y_train = preprocess_data()
    print("Preprocessing done. Shape of train - will be important to put this value in Input_size in predict_XXX.py later:", X_train.shape)
