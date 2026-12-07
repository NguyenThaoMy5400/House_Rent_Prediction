import streamlit as st
from app.pipeline_loader import ModelPredictor
from app.schemas import HouseFeatureInput

st.set_page_config(
    page_title="House Rent Prediction",
    page_icon="🏠",
    layout="centered",
)

@st.cache_resource
def load_predictor():
    return ModelPredictor("artifacts/rent_model_pipeline.joblib")

predictor = load_predictor()

st.title("🏠 House Rent Prediction")
st.caption(f"Model đang sử dụng: **{predictor.model_name}**")

with st.form("rent_form"):
    col1, col2 = st.columns(2)

    with col1:
        city = st.selectbox(
            "Thành phố (City)",
            ["Kolkata", "Mumbai", "Bangalore", "Delhi", "Chennai", "Hyderabad"],
        )
        bhk = st.number_input("Số phòng (BHK)", min_value=1, max_value=10, value=2, step=1)
        size = st.number_input("Diện tích (sq ft)", min_value=11.0, value=1100.0, step=50.0)
        bathroom = st.number_input("Số phòng tắm (Bathroom)", min_value=1, max_value=10, value=2, step=1)

    with col2:
        area_type = st.selectbox(
            "Loại diện tích (Area Type)",
            ["Super Area", "Carpet Area", "Built Area"],
        )
        furnishing_status = st.selectbox(
            "Nội thất (Furnishing Status)",
            ["Semi-Furnished", "Unfurnished", "Furnished"],
        )
        tenant_preferred = st.selectbox(
            "Đối tượng thuê (Tenant Preferred)",
            ["Bachelors/Family", "Bachelors", "Family"],
        )
        floor = st.text_input("Vị trí tầng (Floor)", value="2 out of 5")

    area_locality = st.text_input("Khu vực (Area Locality)", value="Ballygunge")

    submitted = st.form_submit_button("Dự đoán giá thuê", use_container_width=True)

if submitted:
    try:
        input_data = HouseFeatureInput(
            BHK=int(bhk),
            Size=float(size),
            Floor=floor,
            Area_Type=area_type,
            Area_Locality=area_locality,
            City=city,
            Furnishing_Status=furnishing_status,
            Tenant_Preferred=tenant_preferred,
            Bathroom=int(bathroom),
        )
        predicted_rent = predictor.predict([input_data])[0]
        st.success(f"### Giá thuê dự đoán: {predicted_rent:,.2f} INR / tháng")
    except Exception as e:
        st.error(f"Lỗi khi dự đoán: {e}")