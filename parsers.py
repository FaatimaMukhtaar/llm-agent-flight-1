import json, re
from typing import Dict, Any

_PATTERNS = {
    "from":   re.compile(r"\bfrom\s*:\s*([A-Z]{3})\b", re.I),
    "to":     re.compile(r"\bto\s*:\s*([A-Z]{3})\b", re.I),
    "depart": re.compile(r"\bdepart\s*:\s*(\d{4}-\d{2}-\d{2})\b", re.I),
    "return": re.compile(r"\breturn\s*:\s*(\d{4}-\d{2}-\d{2})\b", re.I),
    "adults": re.compile(r"\badults\s*:\s*(\d+)\b", re.I),
    "cabin":  re.compile(r"\bcabin\s*:\s*([a-z]+)\b", re.I),
}

def parse_user_line(line: str) -> Dict[str, Any]:
    line = line.strip()
    # JSON path
    if line.startswith("{") and line.endswith("}"):
        try:
            data = json.loads(line)
            # normalize keys
            return {
                "from":   (data.get("from") or data.get("origin") or "").upper(),
                "to":     (data.get("to") or data.get("destination") or "").upper(),
                "depart": data.get("depart") or data.get("departure_date"),
                "return": data.get("return") or data.get("return_date"),
                "adults": int(data.get("adults")) if data.get("adults") else None,
                "cabin":  (data.get("cabin") or "").upper(),
            }
        except Exception:
            pass
    # key:value path
    out = {"from":"", "to":"", "depart":"", "return":"", "adults":None, "cabin":""}
    for k, rgx in _PATTERNS.items():
        m = rgx.search(line)
        if m:
            out[k] = m.group(1).upper() if k in ("from","to","cabin") else m.group(1)
    if out["adults"] and isinstance(out["adults"], str):
        try: out["adults"] = int(out["adults"])
        except: out["adults"] = None
    return out

def missing_slots(d: Dict[str, Any]):
    required = ["from","to","depart"]
    return [k for k in required if not d.get(k)]
