import sqlite3

def inspect_database(db_name):
    print(f"\n📂 Inspecting: {db_name}")
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()

    # Get all table names
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = cursor.fetchall()
    print("Tables found:", [t[0] for t in tables])

    # For each table, show contents
    for table_name in tables:
        print(f"\n📋 Table: {table_name[0]}")
        try:
            cursor.execute(f"SELECT * FROM {table_name[0]}")
            rows = cursor.fetchall()
            for row in rows:
                print(row)
            if not rows:
                print("(empty)")
        except Exception as e:
            print(f"Error reading {table_name[0]}:", e)

    conn.close()

# 🔍 Run inspection
#inspect_database("token_terminator.db")
inspect_database("users.db")