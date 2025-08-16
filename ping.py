# import pandas as pd
# import random
# from datetime import datetime, timedelta

# # Parameters
# num_chargers = 3
# num_hours = 5
# ping_interval_seconds = 60  # 1 minute
# start_time = datetime.utcnow() - timedelta(hours=num_hours)

# data = []
# timestamps = [start_time + timedelta(seconds=i * ping_interval_seconds) 
#               for i in range(int(num_hours * 3600 / ping_interval_seconds))]

# for charger_idx in range(1, num_chargers + 1):
#     charger_id = f"C{charger_idx:03d}"
#     for ts in timestamps:
#         success_bool = random.choices([True, False], weights=[0.85, 0.15])[0]  # 85% success rate
#         response_ms = random.randint(100, 8000) if success_bool else None
#         data.append({
#             "timestamp": ts.isoformat(),
#             "charger_id": charger_id,
#             "success_bool": success_bool,
#             "response_ms": response_ms
#         })

# df = pd.DataFrame(data)
# df.to_csv("ping_logs.csv", index=False)
# print(f"✅ ping_logs.csv created with {len(df)} rows for {num_chargers} chargers")
import pandas as pd
import numpy as np

# --- 1. Define Charger Performance Profiles ---
# Each profile has a success probability and a response time range [min, max].
profiles = {
    0: {'name': 'Excellent', 'success_p': [0.005, 0.995], 'response_range': [250, 600]},
    1: {'name': 'Good', 'success_p': [0.02, 0.98], 'response_range': [600, 1200]},
    2: {'name': 'Slow but Reliable', 'success_p': [0.01, 0.99], 'response_range': [4000, 15000]},
    3: {'name': 'Average', 'success_p': [0.04, 0.96], 'response_range': [1200, 4000]},
    4: {'name': 'Unreliable', 'success_p': [0.15, 0.85], 'response_range': [500, 5000]},
    5: {'name': 'Failing/Offline', 'success_p': [0.95, 0.05], 'response_range': [0, 0]}
}

# --- 2. Set Up Timeframe and Chargers ---
# Generate timestamps for a full day at 5-minute intervals.
timestamps = pd.to_datetime(np.arange(
    np.datetime64('2025-08-15 00:00:00'),
    np.datetime64('2025-08-16 00:00:00'),
    np.timedelta64(5, 'm')
))

# Total number of chargers from your list.
num_chargers = 214
charger_ids = range(1, num_chargers + 1)

# --- 3. Generate the Data ---
generated_data = []

print(f"Generating data for {num_chargers} chargers...")

# Loop through each charger
for charger_id in charger_ids:
    # Assign a profile based on the charger's ID to ensure variety
    profile_key = charger_id % len(profiles)
    profile = profiles[profile_key]
    
    # Loop through each timestamp for the current charger
    for ts in timestamps:
        # Determine if the connection is successful based on the profile's probability
        success_bool = np.random.choice([0, 1], p=profile['success_p'])
        
        response_ms = 0
        # If successful, generate a random response time within the profile's range
        if success_bool == 1:
            min_ms, max_ms = profile['response_range']
            if min_ms < max_ms:
                response_ms = np.random.randint(min_ms, max_ms)
            else:
                response_ms = 0 # For the failing profile where range is [0,0]

        # Add the new data record
        generated_data.append([ts, charger_id, success_bool, response_ms])

print("Data generation complete.")

# --- 4. Create and Save the CSV File ---
# Convert the list of data into a pandas DataFrame
full_df = pd.DataFrame(generated_data, columns=['timestamp', 'charger_id', 'success_bool', 'response_ms'])

# Save the DataFrame to a CSV file
output_filename = 'ping_logs.csv'
full_df.to_csv(output_filename, index=False)

print(f"Successfully created '{output_filename}' with {len(full_df)} rows.")

# Display the first few rows as a confirmation
print("\nData Preview:")
print(full_df.head())