import pandas as pd
import numpy as np
from scipy.stats import poisson
from elo import ratings

match_cache = {}

df = pd.read_csv("results.csv")

# only uses matches from 2022 onwards (since recent form matters more than 1950s results)
recent = df[df["date"] >= "2022-01-01"].copy()

# NOTE: tournament importance weighting was attempted but reverted.
# Naive weighting (e.g. World Cup 5x, Friendly 1x) inflated stats for teams
# that dominate weak opponents in competitive regional tournaments (e.g. New Zealand
# in Oceania Nations Cup). 
# TODO: If I decide to implement weighting, I also need to implement opponent-strength adjustments.

# league-wide avg goals per team per match
avg_goals = recent["home_score"].mean()

team_stats = {}

for team in set(recent["home_team"]).union(set(recent["away_team"])):
    home_games = recent[recent["home_team"] == team]
    away_games = recent[recent["away_team"] == team]

    games_played = len(home_games) + len(away_games)
    if games_played < 5:
        continue

    goals_scored = home_games["home_score"].sum() + away_games["away_score"].sum()
    goals_conceded = home_games["away_score"].sum() + away_games["home_score"].sum()

    attack = (goals_scored / games_played) / avg_goals
    defense = (goals_conceded / games_played) / avg_goals

    team_stats[team] = {"attack": attack, "defense": defense, "games": games_played}


def predict_match(team1, team2, team_stats, avg_goals):

    key = (team1, team2)
    if key in match_cache:
        return match_cache[key]
    
    stats1 = team_stats[team1]
    stats2 = team_stats[team2]

    # base expected goals from Poisson attack/defense stats
    poisson_goals_1 = stats1["attack"] * stats2["defense"] * avg_goals
    poisson_goals_2 = stats2["attack"] * stats1["defense"] * avg_goals

    # Elo-derived expected goals: scale avg_goals by Elo strength ratio
    # A 400-point Elo gap means the stronger team is ~10x better
    if team1 in ratings and team2 in ratings:
        elo_diff = ratings[team1] - ratings[team2]
        elo_scale = 10 ** (elo_diff / 800)
        elo_goals_1 = avg_goals * elo_scale
        elo_goals_2 = avg_goals / elo_scale

        # blend 40% Poisson (playing style), 60% Elo (opponent-adjusted strength)
        # used 40% elo as it is opponent-adjusted over a big history
        # tuned empirically using backtesting, finding that the 40/60 Poisson/Elo minimised the brier score
        exp_goals_1 = 0.4 * poisson_goals_1 + 0.6 * elo_goals_1
        exp_goals_2 = 0.4 * poisson_goals_2 + 0.6 * elo_goals_2
    else:
        exp_goals_1 = poisson_goals_1
        exp_goals_2 = poisson_goals_2

    max_goals = 7
    # builds a matrix of size 7x7 where each cell [i][j] represents the probability
    # team1 scores i goals and team2 scores j goals.
    prob_matrix = np.zeros((max_goals, max_goals))

    for i in range(max_goals):
        for j in range(max_goals):
            # E.g. Argentina 2 Australia 1, probability of this scoreline occurring is the 
            # independent events of each team scoring the goals against each other, multiplied by each other.
            prob_matrix[i][j] = poisson.pmf(i, exp_goals_1) * poisson.pmf(j, exp_goals_2)

    # sums cases of winning vs drawing vs losing to find P(win), P(draw), P(loss)

    # lower triangle of the matrix (1 row below diagonal due to the -1), includes cases where team1 beats team2
    Pwin = np.sum(np.tril(prob_matrix, -1))
    
    # diagonal of the matrix, includes cases where team1 ties with team2
    Pdraw = np.sum(np.diag(prob_matrix))

    # upper triangle of the matrix (1 row above diagonal due to the 1), includes cases where team2 beats team1
    Ploss = np.sum(np.triu(prob_matrix, 1))

    # at 30+ games, use poisson model, else, use elo rating
    confidence = min(stats1["games"], stats2["games"]) / 30
    confidence = min(confidence, 1.0)

    if team1 in ratings and team2 in ratings:
        # logistic function used to map elos to win probabilities
        elo_exp = 1 / (1 + 10 ** ((ratings[team2] - ratings[team1]) / 400))

        # blends the poisson model with the elo rating model, whereby confidence
        # explains the confidence in the poisson model
        Pwin = confidence * Pwin + (1 - confidence) * elo_exp
        Ploss = confidence * Ploss + (1 - confidence) * (1 - elo_exp)
        Pdraw = 1 - Pwin - Ploss

    result = (exp_goals_1, exp_goals_2, Pwin, Pdraw, Ploss)
    match_cache[key] = result
    return result

if __name__ == "__main__":
    g1, g2, w, d, l = predict_match("Brazil", "Australia", team_stats, avg_goals)
    print(f"Brazil vs Australia")
    print(f"Expected goals: {g1: .2f} - {g2:.2f}")
    print(f"Win: {w:.1%}    Draw: {d:.1%}   Loss: {l:.1%}")
