#!/usr/bin/env python3
import pandas as pd
import json
import ast

def safe_load(x):
    if pd.isna(x):
        return None
    if isinstance(x, (dict, list)):
        return x
    if isinstance(x, str):
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(x)
            except (ValueError, SyntaxError):
                print("Skipping malformed entry:", str(x)[:100])
                return None
    return None
    
def flatten_json_column(df, column_name, id_column=None, sep="_", extra_columns=None):
    """
    Flattens a JSON-like column in a DataFrame into separate columns.
    Handles both valid JSON and Python dict-like strings.
    
    Parameters:
        df: Input DataFrame
        column_name: Column containing nested JSON/dict data
        id_column: Optional column to use as ID for merges
        sep: Separator for nested keys
        extra_columns: List of column names from df to retain in output
    """

    extra_columns = extra_columns or []

    df[column_name] = df[column_name].apply(safe_load)
    df_expanded = df.explode(column_name).reset_index(drop=True)
    flat_df = pd.json_normalize(df_expanded[column_name], sep=sep)

    if id_column:
        flat_df[id_column] = df_expanded[id_column].values

    for col in extra_columns:
        if col in df_expanded.columns:
            flat_df[col] = df_expanded[col].values
        else:
            print(f"Warning: Column '{col}' not found in DataFrame, skipping.")

    flat_df.index = df_expanded.index

    return flat_df

if __name__ == "__main__":
    
    # File directories
    csv_file = "data/all_matches.csv"
    output_file = "data/adc_matches.csv"
    
    # Columns to keep
    usecols = ["metadata.matchId", "info.gameDuration", "region", "tier", "division", "info.participants"]
    
    # Chunking
    chunks = []
    chunk_size = 2000
    
    print(f"Processing {csv_file} in chunks...")
    for i, chunk in enumerate(pd.read_csv(csv_file, usecols=usecols, chunksize=chunk_size)):
        print(f"Chunk {i+1} ({len(chunk)} rows)...")
        
        # Flatten JSON
        flat = flatten_json_column(
            df=chunk,
            column_name="info.participants",
            id_column="metadata.matchId",
            extra_columns=["info.gameDuration", "region", "tier", "division"]
        )
        
        # Filter immediately to save memory
        bottom_flat = flat[(flat.get("teamPosition") == "BOTTOM")]
        # Drop duplicates
        chunks.append(bottom_flat)
        
        print(f"  → {len(flat)} exploded → {len(bottom_flat)} BOTTOM")
    
    print("Concatenating...")
    new_df = pd.concat(chunks, ignore_index=True)
    
    columns_to_keep = [
        'win', 'challenges_hadOpenNexus',
        'allInPings', 'assistMePings', 'basicPings', 'commandPings', 'dangerPings', 'enemyMissingPings', 'enemyVisionPings', 'getBackPings', 'holdPings', 'needVisionPings', 'onMyWayPings', 'retreatPings', 'visionClearedPings',
        'detectorWardsPlaced', 'visionScore', 'visionWardsBoughtInGame', 'wardsKilled', 'wardsPlaced', 'challenges_controlWardsPlaced', 'challenges_visionScoreAdvantageLaneOpponent', 'challenges_visionScorePerMinute', 'challenges_wardsGuarded',
        'assists', 'deaths', 'doubleKills', 'firstBloodAssist', 'firstBloodKill', 'killingSprees', 'kills', 'largestKillingSpree', 'largestMultiKill', 'longestTimeSpentLiving', 'pentaKills', 'quadraKills', 'totalTimeSpentDead', 'tripleKills', 'challenges_12AssistStreakCount', 'challenges_kda', 'challenges_immobilizeAndKillWithAlly', 'challenges_killAfterHiddenWithAlly', 'challenges_killParticipation', 'challenges_killsNearEnemyTurret', 'challenges_killsOnOtherLanesEarlyJungleAsLaner', 'challenges_killsUnderOwnTurret', 'challenges_outnumberedKills', 'challenges_pickKillWithAlly', 'challenges_quickSoloKills', 'challenges_soloKills',
        'baronKills', 'damageDealtToBuildings', 'damageDealtToEpicMonsters', 'damageDealtToObjectives', 'damageDealtToTurrets', 'dragonKills', 'firstTowerAssist', 'firstTowerKill', 'inhibitorKills', 'inhibitorTakedowns', 'inhibitorsLost', 'objectivesStolen', 'objectivesStolenAssists', 'turretKills', 'turretTakedowns', 'turretsLost', 'challenges_dragonTakedowns', 'challenges_elderDragonKillsWithOpposingSoul', 'challenges_elderDragonMultikills', 'challenges_epicMonsterKillsWithin30SecondsOfSpawn', 'challenges_perfectDragonSoulsTaken', 'challenges_quickFirstTurret', 'challenges_turretPlatesTaken',
        'champExperience', 'champLevel', 'challenges_earlyLaningPhaseGoldExpAdvantage', 'challenges_maxLevelLeadLaneOpponent',
        'consumablesPurchased', 'goldEarned', 'goldSpent', 'itemsPurchased', 'challenges_goldPerMinute', 'challenges_laningPhaseGoldExpAdvantage',
        'damageSelfMitigated', 'largestCriticalStrike', 'magicDamageDealt', 'magicDamageDealtToChampions', 'magicDamageTaken', 'physicalDamageDealt', 'physicalDamageDealtToChampions', 'physicalDamageTaken', 'timeCCingOthers', 'totalDamageDealt', 'totalDamageDealtToChampions', 'totalDamageShieldedOnTeammates', 'totalDamageTaken', 'totalHeal', 'totalHealsOnTeammates', 'totalTimeCCDealt', 'totalUnitsHealed', 'trueDamageDealt', 'trueDamageDealtToChampions', 'trueDamageTaken', 'challenges_HealFromMapSources', 'challenges_damagePerMinute', 'challenges_damageTakenOnTeamPercentage', 'challenges_effectiveHealAndShielding',
        'neutralMinionsKilled', 'totalAllyJungleMinionsKilled', 'totalEnemyJungleMinionsKilled', 'totalMinionsKilled', 'challenges_laneMinionsFirst10Minutes', 'challenges_maxCsAdvantageOnLaneOpponent',
        'challenges_abilityUses', 'challenges_acesBefore15Minutes', 'challenges_bountyGold', 'challenges_dodgeSkillShotsSmallWindow', 'challenges_doubleAces', 'challenges_landSkillShotsEarlyGame', 'challenges_skillshotsDodged', 'challenges_skillshotsHit',
        'info.gameDuration', 'region', 'tier', 'division'
    ]
    
    df = new_df[columns_to_keep]
    
    df.to_csv(output_file, index=False)
    print(f"Saved {len(df)} BOTTOM rows to {output_file}")