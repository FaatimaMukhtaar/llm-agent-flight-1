import sqlite3
from datetime import datetime
import uuid
import pandas as pd
import os  # <-- added for absolute path handling

# Convert the flights to present time for our tutorial
def update_dates(file):
    conn = sqlite3.connect(file)
    cursor = conn.cursor()

    tables = pd.read_sql(
        "SELECT name FROM sqlite_master WHERE type='table';", conn
    ).name.tolist()
    tdf = {}
    for t in tables:
        tdf[t] = pd.read_sql(f"SELECT * from {t}", conn)

    example_time = pd.to_datetime(
        tdf["flights"]["actual_departure"].replace("\\N", pd.NaT)
    ).max()
    current_time = pd.to_datetime("now").tz_localize(example_time.tz)
    time_diff = current_time - example_time

    tdf["bookings"]["book_date"] = (
        pd.to_datetime(tdf["bookings"]["book_date"].replace("\\N", pd.NaT), utc=True)
        + time_diff
    )

    datetime_columns = [
        "scheduled_departure",
        "scheduled_arrival",
        "actual_departure",
        "actual_arrival",
    ]
    for column in datetime_columns:
        tdf["flights"][column] = (
            pd.to_datetime(tdf["flights"][column].replace("\\N", pd.NaT)) + time_diff
        )

    for table_name, df in tdf.items():
        df.to_sql(table_name, conn, if_exists="replace", index=False)
    del df
    del tdf
    print(
        f"Updated flights and bookings dates by shifting {time_diff.days} days and {time_diff.seconds//3600} hours."
    )
    conn.commit()
    conn.close()

    return file


# ✅ Point to your correct SQLite database
BASE_DIR = os.path.dirname(__file__)
db_file = os.path.join(BASE_DIR, "travel2.sqlite")
# If needed, you can run: db_file = update_dates(db_file)
