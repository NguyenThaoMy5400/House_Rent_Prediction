import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# =====================================================================
# CẤU HÌNH (BẠN CÓ THỂ ĐỔI CÁC BIẾN NÀY TẠI ĐÂY)
# =====================================================================
DATA_PATH = "House_Rent_Dataset.csv"  # File dataset (đặt cùng thư mục với train.py)
OUTPUT_DIR = "artifacts"              # Thư mục sẽ lưu model đã huấn luyện
MODEL_TYPE = "lr"                     # Chọn: "lr" (Linear Regression) hoặc "gb" (Gradient Boosting)


def parse_floor(floor_str):
    """
    Tách chuỗi cột Floor thành (floor_level, total_floors).
    Ví dụ: '2 out of 5' -> (2, 5)
           'Ground out of 3' -> (0, 3)
    """
    try:
        parts = str(floor_str).split(" out of ")
        total = int(parts[1]) if len(parts) == 2 else np.nan
        level_str = parts[0].strip().lower()

        # Quy ước tầng trệt và tầng hầm là tầng 0
        if level_str in ["ground", "lower basement", "upper basement"]:
            level = 0
        else:
            level = int(level_str)
        return level, total
    except Exception:
        return np.nan, np.nan


def main():
    # 0. Kiểm tra file dữ liệu
    if not os.path.exists(DATA_PATH):
        print(f"[ERROR] Khong tim thay file '{DATA_PATH}'!")
        print(f"[INFO] Vui long dat file '{DATA_PATH}' vao cung thu muc voi train.py roi chay lai.")
        return

    # 1. Đọc dữ liệu
    print(f"[INFO] Dang doc du lieu tu: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    print(f"       Kich thuoc du lieu: {data.shape[0]} dong, {data.shape[1]} cot")

    # 2. Xóa các cột không dùng cho dự đoán
    data = data.drop(columns=["Posted On", "Point of Contact"], errors="ignore")

    # 3. Tiền xử lý đặc trưng Floor -> Floor_Level và Total_Floors
    print("[INFO] Dang xu ly dac trung 'Floor'...")
    data[["Floor_Level", "Total_Floors"]] = data["Floor"].apply(
        lambda x: pd.Series(parse_floor(x))
    )
    floor_level_median = float(data["Floor_Level"].median())
    total_floors_median = float(data["Total_Floors"].median())

    # Điền giá trị trung vị (median) cho các dòng thiếu
    data["Floor_Level"] = data["Floor_Level"].fillna(floor_level_median)
    data["Total_Floors"] = data["Total_Floors"].fillna(total_floors_median)
    data = data.drop(columns=["Floor"])

    # 4. Tiền xử lý Area Locality -> Frequency Encoding
    print("[INFO] Dang ma hoa tan suat cho 'Area Locality'...")
    locality_freq = data["Area Locality"].value_counts(normalize=True)
    default_locality_freq = float(locality_freq.median())
    data["Area_Locality_Freq"] = data["Area Locality"].map(locality_freq)
    data = data.drop(columns=["Area Locality"])

    # 5. Tách X, y và áp dụng Log Transform cho biến mục tiêu Rent
    X = data.drop(columns=["Rent"])
    y = np.log1p(data["Rent"])

    # 6. Chia tập Train và Test (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"[INFO] Da chia du lieu: Train = {X_train.shape[0]} mau, Test = {X_test.shape[0]} mau")

    # 7. Xây dựng bộ tiền xử lý ColumnTransformer
    ordinal_features = ["Furnishing Status"]
    ordinal_categories = [["Unfurnished", "Semi-Furnished", "Furnished"]]

    nominal_features = ["Area Type", "City", "Tenant Preferred"]

    numeric_features = [
        "BHK",
        "Size",
        "Bathroom",
        "Floor_Level",
        "Total_Floors",
        "Area_Locality_Freq",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "ordinal",
                OrdinalEncoder(categories=ordinal_categories),
                ordinal_features,
            ),
            (
                "nominal",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                nominal_features,
            ),
            ("numeric", StandardScaler(), numeric_features),
        ],
        remainder="drop",
    )

    # 8. Khởi tạo mô hình theo lựa chọn MODEL_TYPE
    if MODEL_TYPE == "lr":
        model_name = "Linear Regression"
        regressor = LinearRegression(fit_intercept=True, positive=False)
    elif MODEL_TYPE == "gb":
        model_name = "Gradient Boosting"
        regressor = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=42,
        )
    else:
        raise ValueError(f"MODEL_TYPE '{MODEL_TYPE}' khong hop le! Hay chon 'lr' hoac 'gb'.")

    # Đóng gói bộ tiền xử lý và mô hình vào 1 Pipeline duy nhất
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", regressor)
    ])

    print(f"\n[INFO] Dang huan luyen mo hinh: {model_name}...")
    pipeline.fit(X_train, y_train)
    print("[SUCCESS] Huan luyen hoan tat!")

    # 9. Đánh giá kết quả trên tập Test
    y_pred_log = pipeline.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_true = np.expm1(y_test)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print("\n" + "=" * 50)
    print(f"KET QUA TREN TAP TEST ({model_name}):")
    print(f"   R2 Score : {r2:.4f}")
    print(f"   MAE      : {mae:,.2f} INR")
    print(f"   RMSE     : {rmse:,.2f} INR")
    print("=" * 50 + "\n")

    # 10. Đóng gói Artifact và lưu vào thư mục
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    artifact_path = os.path.join(OUTPUT_DIR, "rent_model_pipeline.joblib")

    model_artifact = {
        "pipeline": pipeline,
        "model_name": model_name,
        "locality_freq": locality_freq.to_dict(),
        "default_locality_freq": default_locality_freq,
        "floor_level_median": floor_level_median,
        "total_floors_median": total_floors_median,
        "metrics": {"r2": r2, "mae": mae, "rmse": rmse},
    }

    joblib.dump(model_artifact, artifact_path)
    print(f"[SUCCESS] Da xuat artifact mo hinh tai: {artifact_path}")
    print("[INFO] San sang de su dung cho FastAPI va Docker.")


if __name__ == "__main__":
    main()
