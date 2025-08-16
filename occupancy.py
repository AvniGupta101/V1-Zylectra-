import pandas as pd
import numpy as np

# --- 1. Define Simulation Parameters ---
num_chargers = 214
charger_ids = range(1, num_chargers + 1)
start_date = '2025-08-15'

# Define a typical daily "busyness" profile (a probability of a slot being occupied for each hour)
# Low overnight, ramps up in the morning, peaks in the evening.
hourly_busyness_profile = [
    0.10, 0.05, 0.05, 0.05, 0.10, 0.20, 0.35, 0.50, # 12am - 7am
    0.65, 0.75, 0.70, 0.65, 0.60, 0.65, 0.70, 0.75, # 8am - 3pm
    0.80, 0.85, 0.90, 0.85, 0.75, 0.60, 0.40, 0.20  # 4pm - 11pm
]

# --- 2. Generate Base Data ---
print("Setting up chargers and timestamps...")

# Create a consistent, random number of total slots for each charger
np.random.seed(42) # Use a seed for reproducibility
total_slots_per_charger = {
    charger_id: np.random.randint(4, 17) for charger_id in charger_ids
}

# Generate hourly timestamps for the entire day
timestamps = pd.to_datetime(pd.date_range(start=start_date, periods=24, freq='H'))

# --- 3. Generate the Occupancy Data ---
generated_data = []
print(f"Generating occupancy data for {num_chargers} chargers...")

# Loop through each charger
for charger_id in charger_ids:
    total_slots = total_slots_per_charger[charger_id]

    # Loop through each hour of the day
    for hour, ts in enumerate(timestamps):
        # Get the probability of a slot being busy for the current hour
        busyness_prob = hourly_busyness_profile[hour]

        # Simulate the number of occupied slots using a binomial distribution
        # This is like flipping a coin 'total_slots' times with a 'busyness_prob' chance of heads (occupied)
        # It ensures occupied_slots never exceeds total_slots
        occupied_slots = np.random.binomial(n=total_slots, p=busyness_prob)

        # Add the new data record
        generated_data.append([ts, charger_id, occupied_slots, total_slots])

print("Data generation complete.")

# --- 4. Create and Save the CSV File ---
# Convert the list of data into a pandas DataFrame
full_df = pd.DataFrame(generated_data, columns=['timestamp', 'charger_id', 'occupied_slots', 'total_slots'])

# Save the DataFrame to a CSV file
output_filename = 'occupancy_logs.csv'
full_df.to_csv(output_filename, index=False)

print(f"Successfully created '{output_filename}' with {len(full_df)} rows.")

# Display the first few rows as a confirmation
print("\nData Preview:")
print(full_df.head())