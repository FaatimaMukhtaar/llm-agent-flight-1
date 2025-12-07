import sqlite3
import os

DB_FILE = "travel2.sqlite"

def create_loose_schema():
    if os.path.exists(DB_FILE):
        try:
            os.remove(DB_FILE)
            print(f"Deleted old {DB_FILE}")
        except Exception:
            print("Could not delete file (might be in use). Proceeding anyway...")

    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    print("Creating FINAL flexible schema...")

    # 1. FLIGHTS
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS flights (
        flight_id INTEGER PRIMARY KEY AUTOINCREMENT,
        flight_no TEXT,
        scheduled_departure TIMESTAMP,
        scheduled_arrival TIMESTAMP,
        departure_airport TEXT,
        arrival_airport TEXT,
        status TEXT,
        aircraft_code TEXT,
        actual_departure TIMESTAMP,
        actual_arrival TIMESTAMP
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

    # 4. TICKET_FLIGHTS (Added passenger_id)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS ticket_flights (
        ticket_no TEXT,
        flight_id INTEGER,
        flight_number TEXT,
        flight_datetime TEXT,
        flight_req_id TEXT,
        fare_conditions TEXT,
        amount REAL,
        passenger_id TEXT,   -- <--- NEWLY ADDED COLUMN
        PRIMARY KEY (ticket_no, flight_id)
    );
    """)

    # 5. FLIGHT_REQUIREMENTS
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS flight_requirements (
        requirement_id TEXT PRIMARY KEY,
        from_location TEXT,
        to_location TEXT,
        date_range_start TEXT,
        date_range_end TEXT,
        adults INTEGER DEFAULT 1,
        cabin TEXT DEFAULT 'ECONOMY',
        status TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    conn.commit()
    print("✅ Success: Database rebuilt with passenger_id included.")
    conn.close()

if __name__ == "__main__":
    create_loose_schema()