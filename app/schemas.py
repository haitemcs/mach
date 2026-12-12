from typing import Literal

from pydantic import BaseModel, Field


class MachineReading(BaseModel):
    machine_type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(ge=250, le=350)
    process_temperature_k: float = Field(ge=250, le=370)
    rotational_speed_rpm: int = Field(ge=0, le=10000)
    torque_nm: float = Field(ge=0, le=200)
    tool_wear_min: int = Field(ge=0, le=500)


class FailurePrediction(BaseModel):
    failure_probability: float
    threshold: float
    prediction: int
    risk_level: Literal["low", "medium", "high"]
    model_version: str
    model_name: str
