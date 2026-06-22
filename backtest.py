import pandas as pd
import numpy as np
from scipy.stats import poisson

df = pd.read_csv("results.csv")

# builds the backtesting model using data up to a cutoff date
def build_model(cutoff_date):

    # anything before cuttoff_date is training data, everything after is what we are testing

    # includes all matches before the tournament
    pre = df[df["date"] < cutoff_date].copy()

    # includes only last 4 years before cutoff_date
    recent = pre[pre["date"] >= str(int(cutoff_date[:4]) - 4) + cutoff_date[4:]]

    avg_goals = recent["home_score"].mean()

    # build Elo ratings from all historical data before cutoff
    elo = {}
    for _, row in pre.iterrows():
        home, away = row["home_team"], row["away_team"]
        r_home = elo.get(home, 1500)
        r_away = elo.get(away, 1500)
        e_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
        if row["home_score"] > row["away_score"]:
            s = 1
        elif row["home_score"] < row["away_score"]:
            s = 0
        else:
            s = 0.5
        elo[home] = r_home + 30 * (s - e_home)
        elo[away] = r_away + 30 * ((1 - s) - (1 - e_home))

    # build attack/defense stats from recent window
    stats = {}
    for team in set(recent["home_team"]).union(set(recent["away_team"])):
        home_games = recent[recent["home_team"] == team]
        away_games = recent[recent["away_team"] == team]
        games = len(home_games) + len(away_games)
        if games < 5:
            continue

        # how many days before the cuttoff each match was
        home_days = (pd.to_datetime(cutoff_date) - pd.to_datetime(home_games["date"])).dt.days
        away_days = (pd.to_datetime(cutoff_date) - pd.to_datetime(away_games["date"])).dt.days

        # exponential decay with half life of 2 years; recent form dominates and old form fades
        home_w = np.exp(-home_days / 730)
        away_w = np.exp(-away_days / 730)

        scored = (home_games["home_score"] * home_w).sum() + (away_games["away_score"] * away_w).sum()
        conceded = (home_games["away_score"] * home_w).sum() + (away_games["home_score"] * away_w).sum()
        total_w = home_w.sum() + away_w.sum()

        stats[team] = {
            "attack": (scored / total_w) / avg_goals,
            "defense": (conceded / total_w) / avg_goals,
        }


    return elo, stats, avg_goals

#includes same logic as predict_match
def predict(team1, team2, elo, stats, avg_goals):
    if team1 not in stats or team2 not in stats:
        if team1 in elo and team2 in elo:
            e = 1 / (1 + 10 ** ((elo[team2] - elo[team1]) / 400))
            return e, 0.15, 1 - e - 0.15
        return 0.33, 0.34, 0.33

    s1, s2 = stats[team1], stats[team2]
    pg1 = s1["attack"] * s2["defense"] * avg_goals
    pg2 = s2["attack"] * s1["defense"] * avg_goals

    if team1 in elo and team2 in elo:
        diff = elo[team1] - elo[team2]
        scale = 10 ** (diff / 800)
        eg1 = avg_goals * scale
        eg2 = avg_goals / scale
        g1 = 0.4 * pg1 + 0.6 * eg1
        g2 = 0.4 * pg2 + 0.6 * eg2
    else:
        g1, g2 = pg1, pg2

    prob = np.zeros((7, 7))
    for i in range(7):
        for j in range(7):
            prob[i][j] = poisson.pmf(i, g1) * poisson.pmf(j, g2)


    w = np.sum(np.tril(prob, -1))
    d = np.sum(np.diag(prob))
    l = np.sum(np.triu(prob, 1))
    return w, d, l

wc_matches = df[df["tournament"] == "FIFA World Cup"]

tournaments = {
    "2018": "2018-06-14",
    "2022": "2022-11-20",
}

# use brier scores to measure how far the predicted probabilites were from what actually occurred

# E.g. actual  = [0, 0, 1]
# predicted = [0.80, 0.10, 0.10]
# brier = (0.80 - 0)^2 + (0.10 - 0)^2 + (0.10 - 1)^2
#       = 0.64 + 0.01 + 0.81
#       = 1.46 - high score = bad prediction

brier_scores = []

for year, cutoff in tournaments.items():
    elo, stats, avg = build_model(cutoff)
    matches = wc_matches[(wc_matches["date"] >= cutoff) & (wc_matches["date"] < str(int(year) + 1))]

    print(f"\n=== {year} World Cup ===")

    for _, row in matches.iterrows():
        home, away = row["home_team"], row["away_team"]
        w, d, l = predict(home, away, elo, stats, avg)

        if row["home_score"] > row["away_score"]:
            actual = [1, 0, 0]
        elif row["home_score"] == row["away_score"]:
            actual = [0, 1, 0]
        else:
            actual = [0, 0, 1]

        predicted = [w, d, l]
        brier = sum((p - a) ** 2 for p, a in zip(predicted, actual))
        brier_scores.append(brier)

        result = "W" if actual[0] else ("D" if actual[1] else "L")
        print(f"  {home:20s} vs {away:20s}  pred: {w:.0%}/{d:.0%}/{l:.0%}  actual: {result}  brier: {brier:.3f}")

avg_brier = sum(brier_scores) / len(brier_scores)
print(f"\nAverage Brier Score: {avg_brier:.4f}")
print(f"Matches scored: {len(brier_scores)}")