import pandas as pd

from pathlib import Path

DATA_PATH = Path("data/processed")

def load_dataset():
    df = pd.read_parquet(DATA_PATH / "redd_merged_wide.parquet")