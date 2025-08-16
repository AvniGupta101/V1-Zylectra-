import pandas as pd
from datetime import datetime, timedelta

# Load your CSV
df = pd.read_csv("occupancy_logs.csv")

# Today and tomorrow
today = datetime.now().date()
tomorrow = today + timedelta(days=1)

# Replace dates for first half of file with today, second half with tomorrow
half = len(df) // 2
df.loc[:half-1, "timestamp"] = df.loc[:half-1, "timestamp"].apply(
    lambda x: str(today) + x[10:]
)
df.loc[half:, "timestamp"] = df.loc[half:, "timestamp"].apply(
    lambda x: str(tomorrow) + x[10:]
)

# Save back
df.to_csv("occupancy_logs.csv", index=False)

print("Updated occupancy_logs.csv with today's and tomorrow's dates.")
