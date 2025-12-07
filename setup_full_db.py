import sqlite3
import os

DB_FILE = "travel2.sqlite"

def create_schema():
    # Force delete the old file to ensure clean schema rebuild
    if os.path.exists(DB_FILE):
        print(f"Deleting old {DB_FILE} to recreate schema...")
        os.remove(DB_FILE)

    print(f"Creating schema in {DB_FILE}...")
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    # 1. FLIGHTS
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS flights (
        flight_id INTEGER PRIMARY KEY AUTOINCREMENT,
        flight_no TEXT NOT NULL,
        scheduled_departure TIMESTAMP NOT NULL,
        scheduled_arrival TIMESTAMP NOT NULL,
        departure_airport TEXT NOT NULL,
        arrival_airport TEXT NOT NULL,
        status TEXT NOT NULL,
        aircraft_code TEXT,
        actual_departure TIMESTAMP,
        actual_arrival TIMESTAMP
    );
    """)

    # 2. BOOKINGS
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS bookings (
        book_ref TEXT PRIMARY KEY,
        book_date TIMESTAMP NOT NULL,
        total_amount REAL NOT NULL
    );
    """)

    # 3. TICKETS
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS tickets (
        ticket_no TEXT PRIMARY KEY,
        book_ref TEXT NOT NULL,
        passenger_id TEXT NOT NULL,
        passenger_name TEXT NOT NULL,
        contact_data TEXT,
        FOREIGN KEY (book_ref) REFERENCES bookings(book_ref)
    );
    """)

    # 4. TICKET_FLIGHTS (Updated with all missing columns)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS ticket_flights (
        ticket_no TEXT NOT NULL,
        flight_id INTEGER,
        flight_number TEXT,      -- Added previously
        flight_datetime TEXT,    -- Added previously
        flight_req_id TEXT,      -- <--- NEWLY ADDED
        fare_conditions TEXT NOT NULL,
        amount REAL NOT NULL,
        PRIMARY KEY (ticket_no, flight_id),
        FOREIGN KEY (ticket_no) REFERENCES tickets(ticket_no),
        FOREIGN KEY (flight_id) REFERENCES flights(flight_id)
    );
    """)

    # 5. FLIGHT_REQUIREMENTS
    # 5. FLIGHT_REQUIREMENTS (FINAL DEFINITIVE VERSION)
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
        flight_req_description TEXT, -- <--- ADD THIS COLUMN
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    conn.commit()
    print("✅ Success: Database rebuilt with ALL required columns.")
    conn.close()

if __name__ == "__main__":
    create_schema()