# db_requirement_proxy.py
import os, sqlite3, json

DB_PATH = os.environ.get("APP_DB_PATH", "app.db")

def _db():
    return sqlite3.connect(DB_PATH)

def fetch_user_flight_search_requirement(passenger_id: str = "", requirement_id: str | None = None, payload: str | dict | None = None) -> dict | None:
    """
    Returns a normalized requirement dict from app.db.
    Order of precedence:
      1) If payload contains requirement_id and full fields -> use it
      2) If requirement_id provided -> fetch by id
      3) Else -> latest row for passenger_id
    """
    # 1) Parse payload if present
    data = {}
    if payload is not None:
        try:
            data = json.loads(payload) if isinstance(payload, str) else dict(payload or {})
        except Exception:
            data = {}
    rid = (requirement_id
           or data.get("requirement_id")
           or "")

    # 1a) If payload already includes all fields, prefer it
    def _norm(d):
        if not d: return None
        origin = d.get("origin") or d.get("from")
        dest   = d.get("destination") or d.get("to")
        depart = d.get("departure_date") or d.get("depart")
        ret    = d.get("return_date") or d.get("return") or ""
        try:
            adults = int(d.get("adults") or 1)
        except Exception:
            adults = 1
        cabin  = (d.get("cabin") or "ECONOMY").upper()
        if origin and dest and depart:
            return {
                "requirement_id": d.get("requirement_id") or rid or "",
                "origin": origin, "destination": dest,
                "departure_date": depart, "return_date": ret,
                "adults": adults, "cabin": cabin,
                "from": origin, "to": dest, "depart": depart, "return": ret
            }
        return None

    from_payload = _norm(data)
    if from_payload:
        return from_payload

    # 2) Fetch from DB (by id if provided)
    q = """
      SELECT id, origin, destination, departure_date, return_date, adults, cabin
      FROM flight_search_requirements
      WHERE {where}
      ORDER BY datetime(created_at) DESC
      LIMIT 1
    """
    args = ()
    if rid:
        where = "id = ?"
        args = (rid,)
    else:
        where = "passenger_id = ?"
        args = (passenger_id or "",)

    with _db() as con:
        row = con.execute(q.format(where=where), args).fetchone()

    if not row:
        return None

    rid2, origin, dest, depart, ret, adults, cabin = row
    return {
        "requirement_id": rid2,
        "origin": origin, "destination": dest,
        "departure_date": depart, "return_date": ret or "",
        "adults": int(adults or 1), "cabin": (cabin or "ECONOMY").upper(),
        # aliases some routers use
        "from": origin, "to": dest, "depart": depart, "return": ret or ""
    }
