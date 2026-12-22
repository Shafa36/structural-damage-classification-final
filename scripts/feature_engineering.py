"""Feature engineering berdasarkan ukuran fisik bangunan."""
import numpy as np


def add_engineered_features(dataframe):
    """Menambahkan rasio tinggi/luas per lantai dan proksi volume bangunan."""
    result = dataframe.copy()
    floors = result["count_floors_pre_eq"].replace(0, np.nan)
    result["height_per_floor"] = result["height_ft_pre_eq"] / floors
    result["area_per_floor"] = result["plinth_area_sq_ft"] / floors
    result["building_volume_proxy"] = result["plinth_area_sq_ft"] * result["height_ft_pre_eq"]
    result.replace([np.inf, -np.inf], np.nan, inplace=True)
    return result
