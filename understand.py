import pandas as pd

df = pd.read_csv("wr_route_player_summary.csv")
print(df.nunique())
