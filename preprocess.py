import pandas as pd

def preprocess_data(df):
    """
    Clean the dataset before training or prediction.
    """

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove missing values
    df = df.dropna()

    return df