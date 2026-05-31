from nba_api.stats.endpoints import leaguegamelog
import pandas as pd

pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 200)

print("Calling the NBA API... (this can take a few moments)")

log = leaguegamelog.LeagueGameLog(
    season="2024-24",
    season_type_all_star="Regular Season"
)

df = log.get_data_frames()[0]

print("Got it. Shape:", df.shape)
print(df.head())