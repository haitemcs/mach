from typing import Literal
from pydantic import BaseModel, Field, model_validator


class MachineReading(BaseModel):
    """Sensor values expected at prediction time."""
    machine_type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(ge=250, le=350)
    process_temperature_k: float = Field(ge=250, le=370)
    rotational_speed_rpm: int = Field(gt=0, le=10000)
    torque_nm: float = Field(gt=0, le=200)
    tool_wear_min: int = Field(ge=0, le=500)

    @model_validator(mode="after")
    def check_temperature_order(self):
        if self.process_temperature_k < self.air_temperature_k:
            raise ValueError("Process temperature should not be below air temperature.")
        return self


class FailurePrediction(BaseModel):
    failure_probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    prediction: int = Field(ge=0, le=1)
    risk_level: Literal["low", "medium", "high"]
    model_version: str
    model_name: str
