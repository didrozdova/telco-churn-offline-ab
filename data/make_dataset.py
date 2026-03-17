from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
import pathlib

RAW_PATH = pathlib.Path("data/raw/telco.csv")
OUT_DIR = pathlib.Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42

# load raw data
def load_raw(path: pathlib.Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw file not found: {path.resolve()}")
    df = pd.read_csv(path)
    return df

# before split
def minimal_standartize(df: pd.DataFrame) -> pd.DataFrame:
    """
    - target to 1/0
    - change types
    - remove unneccesary data

    """
    df = df.copy()

    df['Churn'] = (df['Churn'].astype(str).str.strip().str.lower() == 'yes').astype(int)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop(columns=["customerID"])

    return df

def split(df: pd.DataFrame, seed: int = SEED):
    y = df['Churn']
    X = df.drop(columns=['Churn'])

    # 70/15/15
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, 
        test_size=0.30,
        random_state=seed,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, 
        train_size=0.50,
        random_state=seed,
        stratify=y_tmp
    )

    train_df = X_train.copy()
    train_df['Churn'] = y_train.values

    val_df = X_val.copy()
    val_df['Churn'] = y_val.values

    test_df = X_test.copy()
    test_df['Churn'] = y_test.values

    return train_df, val_df, test_df

def check_split(name: str, df: pd.DataFrame):
    churn_rate = df["Churn"].mean()
    print(f"{name}: shape={df.shape}, churn_rate={churn_rate:.4f}")


def main():
    df = load_raw(RAW_PATH)
    df = minimal_standartize(df)

    train_df, val_df, test_df = split(df)

    check_split('train', train_df)
    check_split('val', val_df)
    check_split('test', test_df)

    train_df.to_csv(OUT_DIR/'train.csv', index=False)
    val_df.to_csv(OUT_DIR/'val.csv', index=False)
    test_df.to_csv(OUT_DIR/'test.csv', index=False)

    print('Saved to:', OUT_DIR.resolve())

if __name__ == '__main__':
    main()