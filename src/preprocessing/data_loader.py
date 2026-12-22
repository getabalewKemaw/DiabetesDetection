from pathlib import Path

import pandas as pd

from src.config import CLEANED_DATA_PATH, RAW_DATA_PATH


def load_data(path: Path | None = None) -> pd.DataFrame:
    """
    Load the diabetes dataset from the specified path.

    Returns:
        pd.DataFrame: A DataFrame containing the diabetes dataset.
    """
    data_path = path or (RAW_DATA_PATH if RAW_DATA_PATH.exists() else CLEANED_DATA_PATH)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Place diabetes.csv in "
            f"{RAW_DATA_PATH.parent} or provide an explicit path."
        )
    try:
        return pd.read_csv(data_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not parse CSV dataset at {data_path}: {exc}") from exc
