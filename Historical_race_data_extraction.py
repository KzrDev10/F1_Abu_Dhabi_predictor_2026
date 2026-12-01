import fastf1
import pandas as pd
import os

os.makedirs('f1_cache', exist_ok=True)
fastf1.Cache.enable_cache('f1_cache')

race_data = []

for year in range(2014,2026):
    print(f"Downloading Abu Dhabi data for {year}")

    try:
        session = fastf1.get_session(year,"Abu Dhabi",'R')
        session.load(telemetry=False, weather=False)
        results = session.results
        
        # Add columns for the year and a unique Race ID so we can group our data for XGBoost
        results['Race_Year'] = year
        results['Race_ID'] = f"Abu_Dhabi_{year}"
# Add this year's data to our master list
        race_data.append(results)
        
    except Exception as e:
        print(f"Skipping {year} due to error: {e}")

# 4. Combine all the individual years into one giant Pandas DataFrame
df = pd.concat(race_data, ignore_index=True)

print(f"\nSuccess! Your dataset has {len(df)} driver results ready for machine learning.")

# Force the file to save directly into your specific F1 project folder
df.to_csv(r'C:\Users\USER\Documents\code\GDG\AI_ML\F1_Abu_Dhabi_prediction_2026\abu_dhabi_historical.csv', index=False)