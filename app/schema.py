from pydantic import BaseModel, Field


class CustomerData(BaseModel):
    gender: str = Field(..., examples=["Female"])
    senior_citizen: int = Field(..., ge=0, le=1, examples=[0])
    partner: str = Field(..., examples=["Yes"])
    dependents: str = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, examples=[12])
    phone_service: str = Field(..., examples=["Yes"])
    internet_service: str = Field(..., examples=["Fiber optic"])
    contract: str = Field(..., examples=["Month-to-month"])
    paperless_billing: str = Field(..., examples=["Yes"])
    payment_method: str = Field(..., examples=["Electronic check"])
    monthly_charges: float = Field(..., ge=0, examples=[79.85])
    total_charges: float = Field(..., ge=0, examples=[950.0])


class PredictionResponse(BaseModel):
    prediction: str
    churn_probability: float
    model_version: str
