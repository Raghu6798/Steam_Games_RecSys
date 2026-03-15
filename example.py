import pandas as pd 

user_id = 259432

recs_df = pd.read_csv(r"C:\Users\Raghu\OneDrive\Documents\BDA\Lab_Activity_6\lab_activity_6\data\raw\recommendations.csv")

recs_df = recs_df[recs_df['user_id'] == user_id]

print(recs_df.head())