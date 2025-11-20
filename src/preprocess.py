import pandas as pd

def load_boston_dataset():
    df = pd.read_csv("data/boston.csv")
    return df

def get_features_and_target(df):
    X = df.drop(columns=["MEDV"])
    y = df["MEDV"]
    return X, y

def basic_cleaning(df):
    df = df.copy()
    df.drop_duplicates(inplace=True)
    df.fillna(df.median(), inplace=True)
    return df
