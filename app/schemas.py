from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.rules import is_allowed_neighborhood


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    area_m2: float | None = Field(default=None, gt=0)
    bedrooms: int | None = Field(default=None, ge=0, le=20)
    bathrooms: int | None = Field(default=None, ge=0, le=20)
    age_years: float | None = Field(default=None, ge=0, le=200)
    distance_center_km: float | None = Field(default=None, ge=0)
    neighborhood: str | None = None

    @field_validator("neighborhood")
    @classmethod
    def validate_neighborhood(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not is_allowed_neighborhood(cleaned):
            raise ValueError(f"Quartier non autorisé : {value}")
        return cleaned
