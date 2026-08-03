import pandas as pd
from functools import lru_cache
from config import DATA_PATH


@lru_cache(maxsize=1)
def get_dataframe() -> pd.DataFrame:
    """Load the Bitext CSV once and cache it for the lifetime of the process."""
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip().str.lower()
    return df