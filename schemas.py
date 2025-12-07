# schemas.py
from pydantic import BaseModel, Field, field_validator, ValidationError
from typing import Optional, Literal
import re
from datetime import datetime

IATA_RE = re.compile(r"^[A-Z]{3}$")

CabinType = Literal["ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST"]

class FlightSearchRequest(BaseModel):
    origin: str = Field(min_length=3, max_length=3)
    destination: str = Field(min_length=3, max_length=3)
    departure_date: str  # YYYY-MM-DD
    return_date: Optional[str] = None
    adults: int = Field(default=1, ge=1, le=9)
    cabin: CabinType = "ECONOMY"

    @field_validator("origin", "destination")
    @classmethod
    def _iata_upper(cls, v: str) -> str:
        v = (v or "").upper()
        if not IATA_RE.match(v):
            raise ValueError("must be a valid IATA code (e.g., YUL)")
        return v

    @staticmethod
    def _validate_date(s: str) -> str:
        # Accept only strict ISO date
        try:
            dt = datetime.strptime(s, "%Y-%m-%d")
        except Exception:
            raise ValueError("must be YYYY-MM-DD")
        # You can enforce 'not in the past' here if you want:
        # if dt.date() < datetime.now().date(): raise ValueError("date is in the past")
        return s

    @field_validator("departure_date")
    @classmethod
    def _check_depart(cls, v: str) -> str:
        return cls._validate_date(v)

    @field_validator("return_date")
    @classmethod
    def _check_return(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        return cls._validate_date(v)

    @field_validator("cabin")
    @classmethod
    def _upper_cabin(cls, v: str) -> str:
        return (v or "ECONOMY").upper()

    @classmethod
    def from_parsed(cls, parsed: dict) -> "FlightSearchRequest":
        """
        Build from the dict produced by parsers.parse_user_line.
        """
        return cls(
            origin=parsed.get("from") or "",
            destination=parsed.get("to") or "",
            departure_date=parsed.get("depart") or "",
            return_date=parsed.get("return") or None,
            adults=parsed.get("adults") or 1,
            cabin=parsed.get("cabin") or "ECONOMY",
        )

def validate_request_from_parsed(parsed: dict):
    """
    Returns (obj, None) on success OR (None, error_message) on failure.
    """
    try:
        obj = FlightSearchRequest.from_parsed(parsed)
        return obj, None
    except ValidationError as ve:
        # produce a concise message
        msgs = []
        for e in ve.errors():
            loc = ".".join(map(str, e.get("loc", [])))
            msgs.append(f"{loc}: {e.get('msg')}")
        return None, "; ".join(msgs)
