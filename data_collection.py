#!/usr/bin/env python3
import os
from dotenv import load_dotenv
import pandas as pd
import requests
import time
import datetime as dt
import argparse

#-----------------------------------------Helper functions-----------------------------------------#

# Function for safe request handling
def safe_request(url, retries=3, delay=5):
    for attempt in range(retries):
        resp = requests.get(url)
        if resp.status_code == 200:
            try:
                return resp.json()
            except ValueError:
                print("Invalid JSON, retrying...")
        elif resp.status_code in [429, 500, 502, 503]:
            wait = int(resp.headers.get("Retry-After", delay))
            print(f"Server error {resp.status_code}, waiting {wait}s before retry {attempt+1}/{retries}")
            time.sleep(wait)
            time.sleep(1)
        else:
            print(f"Unexpected error {resp.status_code}: {resp.text[:200]}")
            break
    return None  # give up after all retries

#-----------------------------------------Data Extraction Functions-----------------------------------------#

# Function for getting match data via API calls (every elo under master)
def get_balanced_match_data(regions, tiers, divisions, matches_per_combo, max_puuids_per_combo):
    """
    Collect balanced matches: same quota per region-tier-div combo.
    Returns concatenated DF.
    """
    global start_time, end_time
    
    all_dfs = []
    for region in regions:
        # Convert region for V5 API
        if region in ["jp1", "kr"]:
            region_v5 = "asia"
        elif region in ["br1", "la1", "la2", "na1"]:
            region_v5 = "americas"
        elif region in ["oc1", "sg2", "tw2", "vn2"]:
            region_v5 = "sea"
        else:
            region_v5 = "europe"
            
        for tier in tiers:
            for div in divisions:
                print(f"Processing {region} {tier} {div}...")
                combo_quota = 0  # Matches collected for this combo
                puuids = set()
                page = 1
                
                # Sample PUUIDs from league entries until enough or quota proxy
                while len(puuids) < max_puuids_per_combo:
                    league_url = f"https://{region}.api.riotgames.com/lol/league/v4/entries/RANKED_SOLO_5x5/{tier}/{div}?page={page}&api_key={api_key}"
                    entries = safe_request(league_url)
                    if not entries:
                        break
                    for entry in entries[:max_puuids_per_combo]:  # Limit per page to avoid overload
                        puuid = entry["puuid"]
                        if puuid and (len(puuids) < max_puuids_per_combo):
                            puuids.add(puuid)
                    page += 1
                    time.sleep(0.1)  # Rate limit
                
                print(f"Sampled {len(puuids)} PUUIDs for {region}-{tier}-{div}")
                
                # Fetch matches from these PUUIDs until quota
                combo_df = pd.DataFrame()
                match_url = f"https://{region_v5}.api.riotgames.com/lol/match/v5/matches/"
                match_id_url_base = f"https://{region_v5}.api.riotgames.com/lol/match/v5/matches/by-puuid/"
                queue = 420  # Solo/Duo ranked
                if puuids: # Dynamic adjustment for even selection of games per puuid
                    num_puuids = len(puuids)
                    base = matches_per_combo // num_puuids
                    extra = matches_per_combo % num_puuids
                    max_games_per_puuid = base + extra + 2  # Even split + buffer
                else:
                    max_games_per_puuid = 20  # Fallback
                
                for puuid in list(puuids):
                    if combo_quota >= matches_per_combo:
                        break
                    
                    run = True
                    run_num = 0
                    num_games = max_games_per_puuid
                    match_ids = []
                    
                    while run:
                        start = run_num * 100
                        end = min(num_games, 100)
                        num_games -= end
                        run = num_games > 0
                        run_num += 1
                        
                        api = match_id_url_base + f"{puuid}/ids?startTime={start_time}&endTime={end_time}&queue={queue}&start={start}&count={end}&api_key={api_key}"
                        ids = safe_request(api)
                        if ids:
                            match_ids.extend(ids)
                            print(f"{len(match_ids)} match IDs for {puuid[:8]}...")
                        else:
                            print("Failed to fetch match IDs.")
                            break
                        time.sleep(1.5)
                    
                    # Fetch details
                    for i, match_id in enumerate(match_ids):
                        if combo_quota >= matches_per_combo:
                            break
                        
                        if i > 0 and i % 100 == 0:
                            print(f"Processed {i} matches. Waiting 2 min...")
                            time.sleep(120)
                        
                        time.sleep(0.5)
                        
                        match_data = safe_request(f"{match_url}{match_id}?api_key={api_key}")
                        
                        if match_data:
                            # Check game duration
                            try:
                                duration = match_data.get("info", {}).get("gameDuration", 0)
                            except (AttributeError, KeyError):
                                duration = 0
                            
                            if duration < 300:
                                continue  # Skip remake entirely
                            temp = pd.json_normalize(match_data)
                            combo_df = pd.concat([combo_df, temp], ignore_index=True)
                            combo_quota+=1
                            #print(f"{combo_quota}/{matches_per_combo} {tier} {div} matches ({i+1}/{len(match_ids)})") # Good for debugging
                        else:
                            print(f"Failed {match_id}, skipping...")
                
                # Save combo_df as CSV for this division
                div_csv = f"data/{region}_{tier}_{div}_matches.csv"
                os.makedirs(os.path.dirname(div_csv), exist_ok=True)
                combo_df.to_csv(div_csv, index=False)
                
                all_dfs.append(combo_df)
                print(f"Collected {len(combo_df)} matches for {region}-{tier}-{div}")
    
    full_df = pd.concat(all_dfs, ignore_index=True)
    return full_df

# Function for getting match data via API calls (master to challenger)
def get_high_elo_match_data(regions, elos, matches_per_region, max_puuids_per_region):
    """
    High-elo-only version: uses /lol/league/v4/{elo}/by-queue/420.
    No divisions; balances by region only. Same quota/sampling as base func.
    """
    global start_time, end_time
    
    all_dfs = []
    for elo in elos:
        for region in regions:
            # Convert region for V5 API
            if region in ["jp1", "kr"]:
                region_v5 = "asia"
            elif region in ["br1", "la1", "la2", "na1"]:
                region_v5 = "americas"
            elif region in ["oc1", "sg2", "tw2", "vn2"]:
                region_v5 = "sea"
            else:
                region_v5 = "europe"
            
            print(f"Processing {elo} {region}...")
            combo_quota = 0  # Matches for this region
            puuids = set()
            
            # Sample PUUIDs from leaderboard
            elo_url = f"https://{region}.api.riotgames.com/lol/league/v4/{elo}/by-queue/RANKED_SOLO_5x5?api_key={api_key}"
            entries = safe_request(elo_url)
            if not entries or not entries.get("entries"):
                print(f"No {elo} data for {region}")
                continue
            
            # Take first N active players (entries sorted by LP)
            for entry in entries["entries"][:max_puuids_per_region * 2]:  # Buffer for invalids
                puuid = entry["puuid"]
                if puuid:
                    puuids.add(puuid)
                    if len(puuids) >= max_puuids_per_region:
                        break
                time.sleep(0.1)
            
            print(f"Sampled {len(puuids)} {elo} PUUIDs for {region}")
            
            # Fetch matches from these PUUIDs until quota
            combo_df = pd.DataFrame()
            match_url = f"https://{region_v5}.api.riotgames.com/lol/match/v5/matches/"
            match_id_url_base = f"https://{region_v5}.api.riotgames.com/lol/match/v5/matches/by-puuid/"
            queue = 420
            if puuids: # Dynamic adjustment for even selection of games per puuid
                num_puuids = len(puuids)
                base = matches_per_region // num_puuids
                extra = matches_per_region % num_puuids
                max_games_per_puuid = base + extra + 2  # Even split + buffer
            else:
                max_games_per_puuid = 20  # Fallback
            
            for puuid in list(puuids):
                if combo_quota >= matches_per_region:
                    break
                
                run = True
                run_num = 0
                num_games = max_games_per_puuid
                match_ids = []
                
                while run:
                    start = run_num * 100
                    end = min(num_games, 100)
                    num_games -= end
                    run = num_games > 0
                    run_num += 1
                    
                    api = match_id_url_base + f"{puuid}/ids?startTime={start_time}&endTime={end_time}&queue={queue}&start={start}&count={end}&api_key={api_key}"
                    ids = safe_request(api)
                    if ids:
                        match_ids.extend(ids)
                        print(f"{len(match_ids)} match IDs for {puuid[:8]}...")
                    else:
                        print("Failed to fetch match IDs.")
                        break
                    time.sleep(1.5)
                
                # Fetch details
                    for i, match_id in enumerate(match_ids):
                        if combo_quota >= matches_per_region:
                            break
                        
                        if i > 0 and i % 100 == 0:
                            print(f"Processed {i} matches. Waiting 2 min...")
                            time.sleep(120)
                        
                        time.sleep(0.5)
                        
                        match_data = safe_request(f"{match_url}{match_id}?api_key={api_key}")
                        
                        if match_data:
                            # Check game duration
                            try:
                                duration = match_data.get("info", {}).get("gameDuration", 0)
                            except (AttributeError, KeyError):
                                duration = 0
                            
                            if duration < 300:
                                continue  # Skip remake entirely
                            temp = pd.json_normalize(match_data)
                            combo_df = pd.concat([combo_df, temp], ignore_index=True)
                            combo_quota+=1
                            #print(f"{combo_quota}/{matches_per_combo} {tier} {div} matches ({i+1}/{len(match_ids)})") # Good for debugging
                    else:
                        print(f"Failed {match_id}, skipping...")
            
            # Save combo_df as CSV for this division
            div_csv = f"data/{region}_{elo}_matches.csv"
            os.makedirs(os.path.dirname(div_csv), exist_ok=True)
            combo_df.to_csv(div_csv, index=False)
                
            all_dfs.append(combo_df)
            print(f"Collected {len(combo_df)} matches for {region}-{elo}")
    
    full_df = pd.concat(all_dfs, ignore_index=True)
    return full_df

#-----------------------------------------Default values-----------------------------------------#
# Start and end time
start_dt = dt.datetime(2026, 1, 21, 0, 0, 0, tzinfo=dt.timezone.utc) # Patch 26.2 --> Close to season 2026 start
end_dt   = dt.datetime(2026, 3, 4, 23, 59, 59, tzinfo=dt.timezone.utc) # 4th March 2026
start_time = int(start_dt.timestamp())  # epoch seconds
end_time   = int(end_dt.timestamp())

# Regions and ranks
default_regions=["br1", "eun1", "euw1", "jp1", "kr", "la1", "la2", "me1", "na1", "oc1", "ru", "sg2", "tr1", "tw2", "vn2"]
default_tiers=["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND"]
default_divisions=["I", "II", "III", "IV"]
default_elos=["masterleagues", "grandmasterleagues", "challengerleagues"]

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Collect LoL match data")
    parser.add_argument("--regions", nargs="+", default=default_regions, help="Included regions, e.g. euw1")
    parser.add_argument("--tiers", nargs="+", default=default_tiers, help="Included tiers, e.g. GOLD")
    parser.add_argument("--divisions", nargs="+", default=default_divisions, help="Included division, e.g. III")
    parser.add_argument("--elos", nargs="+", default=default_elos, help="Included high-elo tiers, e.g. challengerleagues")
    parser.add_argument("--matches-per-combo", type=int, default=200, help="Number of matches per unique region-tier-division-combo. Default is: 200.")
    parser.add_argument("--max-puuids-per-combo", type=int, default=20, help="Maximum number of possible players used for match extraction per unique region-tier-division-combo. Default is: 20.")
    parser.add_argument("--mode", type=str, choices=["low", "high", "all"], default="all", help="Ranked queues to run: 'low' for elo below Master, 'high' for Master to Challenger, 'all' (default)")
    args = parser.parse_args()
    
    # Get API key
    load_dotenv()
    api_key = os.environ.get("API_KEY")
    if not api_key:
        print("ERROR: Set API_KEY env var")
        exit(1)
    
    # Ensure there is a location for CSV saves
    os.makedirs("data", exist_ok=True)
    
    if args.mode=="all":
        print("Collecting data from all ranked queues...")
        df = get_balanced_match_data(regions=args.regions, tiers=args.tiers, divisions=args.divisions, matches_per_combo=args.matches_per_combo, max_puuids_per_combo=args.max_puuids_per_combo)
        df_high = get_high_elo_match_data(regions=args.regions, elos=args.elos, matches_per_region=args.matches_per_combo, max_puuids_per_region=args.max_puuids_per_combo)
        
    elif args.mode=="low":
        print("Collecting data only from ranked queues below Master...")
        df = get_balanced_match_data(regions=args.regions, tiers=args.tiers, divisions=args.divisions, matches_per_combo=args.matches_per_combo, max_puuids_per_combo=args.max_puuids_per_combo)
        
    else:   
        print("Collecting data only from Master, Grandmaster, and Challenger ranked queues...")
        df_high = get_high_elo_match_data(regions=args.regions, elos=args.elos, matches_per_region=args.matches_per_combo, max_puuids_per_region=args.max_puuids_per_combo)