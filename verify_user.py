import pandas as pd
import json
import os

def check_genres(target_user_id):
    print(f"--- Deep Dive: Genres for User {target_user_id} ---")
    
    # 1. Load Metadata (Large JSON)
    # We'll read it line by line to save memory
    meta_path = "data/raw/games_metadata.json"
    app_meta = {}
    with open(meta_path, 'r', encoding='utf-8') as f:
        for line in f:
            obj = json.loads(line)
            app_meta[obj['app_id']] = obj.get('tags', [])

    # 2. Get User History
    recs_path = "data/raw/recommendations.csv"
    games_path = "data/raw/games.csv"
    games_df = pd.read_csv(games_path)
    
    user_history_ids = []
    chunk_size = 500000
    for chunk in pd.read_csv(recs_path, chunksize=chunk_size):
        user_rows = chunk[(chunk['user_id'] == target_user_id) & (chunk['is_recommended'] == True)]
        if not user_rows.empty:
            user_history_ids.extend(user_rows['app_id'].tolist())

    print("\n[USER HISTORY GENRES]")
    for aid in user_history_ids:
        title = games_df[games_df['app_id'] == aid]['title'].values[0]
        tags = app_meta.get(aid, [])
        print(f"- {title}: {tags[:5]}")

    # 3. Get Recommendations
    rec_titles = [
        "Space Empires: Starfury",
        "FAUN AIR -フォーンアイル-",
        "Flowers for You: a pleasant walk",
        "Beta Runner",
        "The Slaughter: Magdalene"
    ]
    
    print("\n[RECOMMENDED GENRES]")
    for title in rec_titles:
        row = games_df[games_df['title'] == title]
        if not row.empty:
            aid = row['app_id'].values[0]
            tags = app_meta.get(aid, [])
            print(f"- {title}: {tags[:5]}")

if __name__ == "__main__":
    check_genres(259432)
