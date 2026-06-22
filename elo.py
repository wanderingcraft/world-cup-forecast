import pandas as pd

# Updates the elo rating of the two teams depending on their respective performances
def elo_update(r_home, r_away, home_score, away_score, k = 30):

    # Logistic function used to map current elos to win probabilities for each team
    e_home = 1 / (1 + 10 ** ((r_away - r_home) / 400 ))
    e_away = 1 - e_home

    if home_score > away_score:
        s_home, s_away = 1, 0
    elif home_score < away_score:
        s_home, s_away = 0, 1
    else:
        s_home, s_away = 0.5, 0.5

    # update: if you beat the expectations, rating increases; if you underperform, rating decreases
    # if expected to win, small elo win for winner, small elo loss for loser
    # if upset, big elo win for the winner and big elo loss for loser 
    r_home_new = r_home + k * (s_home - e_home)
    r_away_new = r_away + k * (s_away - e_away)

    return r_home_new, r_away_new 

df = pd.read_csv("results.csv")

ratings = {}
DEFAULT_RATING = 1500

for index, row in df.iterrows():
    home = row["home_team"]
    away = row["away_team"]

    r_home = ratings.get(home, DEFAULT_RATING)
    r_away = ratings.get(away, DEFAULT_RATING)

    r_home_new, r_away_new = elo_update(r_home, r_away, row["home_score"], row["away_score"])

    ratings[home] = r_home_new
    ratings[away] = r_away_new

if __name__ == "__main__":
    sorted_ratings = sorted(ratings.items(), key=lambda x: x[1], reverse = True)

    for team, rating in sorted_ratings[:20]:
        print(f"{team:25s} {rating:.0f}")


