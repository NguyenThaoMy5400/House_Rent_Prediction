from typing import List, Tuple
import joblib
import numpy as np
import pandas as pd
from app.schemas import HouseFeatureInput


class ModelPredictor:
    def __init__(self, artifact_path: str):
        artifact = joblib.load(artifact_path)
        self.pipeline = artifact["pipeline"]
        self.model_name = artifact.get("model_name", "Unknown Model")
        self.locality_freq = artifact["locality_freq"]
        self.default_locality_freq = artifact["default_locality_freq"]
        self.floor_level_median = artifact["floor_level_median"]
        self.total_floors_median = artifact["total_floors_median"]
        self.metrics = artifact.get("metrics", {})

    def _parse_floor(self, floor_str: str) -> Tuple[float, float]:
        """Tach chuoi floor thanh (floor_level, total_floors)."""
        try:
            parts = str(floor_str).split(" out of ")
            total = (
                int(parts[1]) if len(parts) == 2 else self.total_floors_median
            )
            level_str = parts[0].strip().lower()

            if level_str in ["ground", "lower basement", "upper basement"]:
                level = 0
            else:
                level = int(level_str)
            return float(level), float(total)
        except Exception:
            return self.floor_level_median, self.total_floors_median

    def preprocess_input(self, inputs: List[HouseFeatureInput]) -> pd.DataFrame:
        """Chuyen doi danh sach HouseFeatureInput thanh DataFrame san sang cho Pipeline."""
        rows = []
        for item in inputs:
            data_dict = item.model_dump(by_alias=True)

            floor_level, total_floors = self._parse_floor(data_dict["Floor"])

            # Map tan suat khu vuc, neu la khu vuc moi thi fallback sang default_locality_freq
            loc = data_dict.get("Area Locality", "")
            loc_freq = self.locality_freq.get(loc, self.default_locality_freq)

            row = {
                "BHK": data_dict["BHK"],
                "Size": data_dict["Size"],
                "Bathroom": data_dict["Bathroom"],
                "Furnishing Status": data_dict["Furnishing Status"],
                "Area Type": data_dict["Area Type"],
                "City": data_dict["City"],
                "Tenant Preferred": data_dict["Tenant Preferred"],
                "Floor_Level": floor_level,
                "Total_Floors": total_floors,
                "Area_Locality_Freq": loc_freq,
            }
            rows.append(row)

        return pd.DataFrame(rows)

    def predict(self, inputs: List[HouseFeatureInput]) -> List[float]:
        """Du doan gia thue va chuyen ve scale goc (INR)."""
        df = self.preprocess_input(inputs)
        # Pipeline tra ve ket qua tren log scale: log1p(Rent)
        preds_log = self.pipeline.predict(df)
        # Chuyen ve gia goc: expm1(y) = exp(y) - 1
        preds_actual = np.expm1(preds_log)
        # Lam tron 2 chu so thap phan
        return [round(float(p), 2) for p in preds_actual]

