import sqlite3

con = sqlite3.connect("travel2.sqlite")
cur = con.cursor()

# Create the missing table (if it doesn't exist)
cur.execute("""
CREATE TABLE IF NOT EXISTS flight_requirements (
  requirement_id TEXT PRIMARY KEY,
  passenger_id TEXT,
  flight_req_description TEXT,
  departure_time TEXT
)
""")

# Seed a demo record (the assistant will use it)
cur.execute("""
INSERT OR IGNORE INTO flight_requirements
(requirement_id, passenger_id, flight_req_description, departure_time)
VALUES (?,?,?,?)
""", ("req-demo", "P001", "Montreal to Calgary on 2025-12-26", "2025-12-26"))

con.commit()
con.close()
print("? flight_requirements table created and seeded.")
