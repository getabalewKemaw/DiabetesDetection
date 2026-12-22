import pandas as pd
import pytest

from src.preprocessing.clean_data import clean_data
from src.preprocessing.feature_engineering import create_features


def sample_frame():
    return pd.DataFrame(
        {
            "id": [1],
            "chol": [180],
            "stab.glu": [100],
            "hdl": [50],
            "ratio": [3.6],
            "glyhb": [5.2],
            "location": [" Buckingham "],
            "age": [40],
            "gender": [" female "],
            "height": [70],
            "weight": [160],
            "frame": [" medium "],
            "bp.1s": [120],
            "bp.1d": [80],
            "waist": [32],
            "hip": [40],
            "time.ppn": [2],
        }
    )


def test_clean_data_strips_categories():
    result = clean_data(sample_frame())
    assert result.loc[0, "location"] == "Buckingham"
    assert result.loc[0, "gender"] == "female"
    assert result.loc[0, "frame"] == "medium"


def test_create_features_calculates_bmi_and_whr():
    result = create_features(sample_frame())
    assert result.loc[0, "bmi"] == pytest.approx(22.96, rel=1e-2)
    assert result.loc[0, "waist_hip_ratio"] == pytest.approx(0.8)


def test_create_features_handles_zero_denominators():
    result = create_features(sample_frame().assign(height=0, hip=0))
    assert pd.isna(result.loc[0, "bmi"])
    assert pd.isna(result.loc[0, "waist_hip_ratio"])
