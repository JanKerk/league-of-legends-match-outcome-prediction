import glob
import os
import pandas as pd

# File locations
data_dir = "data"
output_file = "data/all_matches.csv"

# Find all CSV files
csv_files = glob.glob(os.path.join(data_dir, "*.csv"))

if not csv_files:
    print("No CSV files found in data/")
else:
    dfs = []
    for f in csv_files:
        filename = os.path.basename(f)
        # Parse filename like "br1_BRONZE_I_matches.csv" or "br1_challengerleagues_matches.csv"
        clean_name = filename.replace('.csv', '').replace('_matches', '')
        parts = clean_name.split('_')
        
        if len(parts) >= 3:
            region = parts[0]
            tier = parts[1]
            division = parts[2]
        elif len(parts) == 2:
            region = parts[0]
            tier = parts[1]
            division = pd.NA
        else:
            region = tier = division = 'unknown'  # Fallback
        
        # Read CSV and add new columns
        df = pd.read_csv(f)
        df['region'] = region
        df['tier'] = tier
        df['division'] = division
        dfs.append(df)
    
    # Merge all
    merged_df = pd.concat(dfs, ignore_index=True)
    
    # Save merged
    merged_df.to_csv(output_file, index=False)
    print(f"Merged {len(csv_files)} files ({merged_df.shape[0]} rows total) -> {output_file}")