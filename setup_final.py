import sqlite3
import os
import uuid
import json
from datetime import datetime

# --- IMPORTANT: Ensure this matches the database file name your agent uses ---
DB_FILE = "travel2.sqlite" 

def create_full_schema():
    if os.path.exists(DB_FILE):
        try:
            os.remove(DB_FILE)
            print(f"Deleted old {DB_FILE}")
        except Exception:
            print("Could not delete old database file (might be locked).")

    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    print("Creating FINAL comprehensive schema...")

    # 1. FLIGHTS (Reference table)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS flights (
        flight_id INTEGER PRIMARY KEY AUTOINCREMENT,
        flight_no TEXT,
        scheduled_departure TIMESTAMP,
        scheduled_arrival TIMESTAMP,
        departure_airport TEXT,
        arrival_airport TEXT,
        status TEXT,
        aircraft_code TEXT
    );
    """)

    # 2. BOOKINGS
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS bookings (
        book_ref TEXT PRIMARY KEY,
        book_date TIMESTAMP,
        total_amount REAL
    );
    """)

    # 3. TICKETS
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tickets (
        ticket_no TEXT PRIMARY KEY,
        book_ref TEXT,
        passenger_id TEXT,
        passenger_name TEXT,
        contact_data TEXT
    );
    """)

    # 4. TICKET_FLIGHTS (All columns required by book_flight tool)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS ticket_flights (
        ticket_no TEXT,
        flight_id INTEGER,
        flight_number TEXT,
        flight_datetime TEXT,
        flight_req_id TEXT,
        passenger_id TEXT,  
        fare_conditions TEXT,
        amount REAL,
        PRIMARY KEY (ticket_no, flight_id)
    );
    """)

    # 5. FLIGHT_REQUIREMENTS (All columns required by sync_flight_requirements_to_db tool)
    # Note: We must include all priority fields used by the Python code.
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS flight_requirements (
        requirement_id TEXT PRIMARY KEY,
        passenger_id TEXT,
        flight_req_description TEXT, -- <--- Required by primary_assistant_tools.py
        departure_airport JSON,      -- <--- Required by intent_tools.py
        arrival_airport JSON,        -- <--- Required by intent_tools.py
        departure_time JSON,         -- <--- Required by intent_tools.py
        budget JSON,                 -- <--- Required by intent_tools.py
        status TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # --- Seed a demo record for the agent to start with ---
    demo_req_data = {
        "priority_1": ["2025-12-26T00:00:00", "2025-12-26T23:59:59"]
    }
    
    cursor.execute(
        "INSERT OR IGNORE INTO flight_requirements (requirement_id, passenger_id, flight_req_description, departure_airport, arrival_airport, departure_time, budget) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            str(uuid.uuid4()),
            "P001",
            "Demo: Montreal to Calgary",
            json.dumps({"priority_1": "YUL"}), # JSON
            json.dumps({"priority_1": "YYC"}), # JSON
            json.dumps(demo_req_data),         # JSON
            json.dumps({"priority_1": [0, 500]}),
        ),
    )


    conn.commit()
    conn.close()
    print("✅ Success: Database fully rebuilt with fixed schema.")

if __name__ == "__main__":
    create_full_schema()