from typing import List, Literal
from pydantic import BaseModel, ConfigDict, Field


class HouseFeatureInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    BHK: int = Field(
        ..., ge=1, le=10, description="So phong ngu, phong khach, bep", examples=[2]
    )
    Size: float = Field(
        ..., gt=10, description="Dien tich can nha (sq ft)", examples=[1100.0]
    )
    Floor: str = Field(
        ...,
        description="Vi tri tang (vi du: '2 out of 5', 'Ground out of 2')",
        examples=["2 out of 5"],
    )
    Area_Type: Literal["Super Area", "Carpet Area", "Built Area"] = Field(
        ..., alias="Area Type", examples=["Super Area"]
    )
    Area_Locality: str = Field(
        ..., alias="Area Locality", examples=["Ballygunge"]
    )
    City: Literal[
        "Kolkata", "Mumbai", "Bangalore", "Delhi", "Chennai", "Hyderabad"
    ] = Field(..., examples=["Kolkata"])
    Furnishing_Status: Literal["Unfurnished", "Semi-Furnished", "Furnished"] = (
        Field(..., alias="Furnishing Status", examples=["Semi-Furnished"])
    )
    Tenant_Preferred: Literal["Bachelors/Family", "Bachelors", "Family"] = Field(
        ..., alias="Tenant Preferred", examples=["Bachelors/Family"]
    )
    Bathroom: int = Field(
        ..., ge=1, le=10, description="So phong tam", examples=[2]
    )


class PredictionOutput(BaseModel):
    predicted_rent: float = Field(..., description="Gia thue du doan theo thang")
    currency: str = "INR"
    model_used: str = Field(..., description="Ten mo hinh su dung")


class BatchHouseFeatureInput(BaseModel):
    houses: List[HouseFeatureInput]


class BatchPredictionOutput(BaseModel):
    total: int
    predictions: List[PredictionOutput]

