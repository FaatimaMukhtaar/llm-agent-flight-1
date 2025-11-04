import os, db_connection
print("DB path:", db_connection.db_file)
print("Exists:", os.path.exists(db_connection.db_file))
