import fastf1
import pandas as pd

# 1. Point to your existing cache folder (double-check if yours is named 'f1_cache' or 'fi_cache')
fastf1.Cache.enable_cache('f1_cache')

# 2. Fetch the 2026 schedule and keep only completed Grand Prix rounds
schedule = fastf1.get_event_schedule(2026)
today = pd.Timestamp.now()
event_dates = pd.to_datetime(schedule['EventDate']).dt.tz_localize(None)

completed_races = schedule[(schedule['RoundNumber'] > 0) & (event_dates < today)]

all_2026_results = []

# 3. Download race results only (skips telemetry/laps to keep it fast)
for _, race in completed_races.iterrows():
    round_num = int(race['RoundNumber'])
    event_name = race['EventName']
    print(f"Downloading Round {round_num}: {event_name}...")

    try:
        session = fastf1.get_session(2026, round_num, 'R')
        session.load(laps=False, telemetry=False, weather=False, messages=False)

        results = session.results.copy()

        # Metadata columns to match your historical dataset
        results['Race_Year'] = 2026
        results['RoundNumber'] = round_num
        results['Race_ID'] = f"{event_name.replace(' ', '_')}_2026"
        results['Is_Abu_Dhabi'] = 0

        all_2026_results.append(results)
    except Exception as e:
        print(f"Skipping Round {round_num} ({event_name}): {e}")

# 4. Combine and save without the Unnamed: 0 index column
df_2026 = pd.concat(all_2026_results, ignore_index=True)
df_2026.to_csv('f1_2026_season.csv', index=False)

print(f"\nDone! Saved {len(df_2026)} rows across {df_2026['RoundNumber'].nunique()} races to f1_2026_season.csv.")