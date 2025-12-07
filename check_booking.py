import sqlite3
import pandas as pd

conn = sqlite3.connect("travel2.sqlite")
print("--- FLIGHTS BOOKED ---")
print(pd.read_sql_query("SELECT * FROM ticket_flights", conn))
conn.close()