import sqlite3
import pandas as pd

# Connect to your fixed database
conn = sqlite3.connect("travel2.sqlite")

# Read the ticket_flights table
try:
    df = pd.read_sql_query("SELECT * FROM ticket_flights", conn)
    if df.empty:
        print("No tickets found yet.")
    else:
        print("\n🎟️  YOUR BOOKED TICKETS 🎟️")
        print(df.to_string(index=False))
except Exception as e:
    print(f"Error reading database: {e}")

conn.close()