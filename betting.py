import pandas as pd
import numpy as np
from backtest import build_model, predict, df

# Simulates what a bookmaker (e.g., DraftKings) would offer as betting odds.
# Bookmakers estimate probabilities slightly differently than the model, simulated using the noise variable
# Bookmaker profits using margins also simulated
def simulate_market_odds(true_w, true_d, true_l):
    # Bookmakers don't know exact probabilities — add small random error to simulate this
    noise = np.random.normal(0, 0.05, 3)
    market = np.array([true_w, true_d, true_l]) + noise
    # Keep probabilities in a realistic range (no 0% or 100%)
    market = np.clip(market, 0.05, 0.95)
    # Rescale so probabilities add up to 100%
    market = market / market.sum()

    # 8% house edge: bookmakers pay out less than fair odds to guarantee profit
    margin = 1.08
    odds_w = margin / market[0]
    odds_d = margin / market[1]
    odds_l = margin / market[2]
    return odds_w, odds_d, odds_l, market

# Returns a bet using kelly's criterion, used by professional bettors and hedge funds to determine
# the optimal bet size. Bet big when the edge is large, bet small when the edge is slim,
# and don't bet at all when there's no edge.
def kelly_bet(my_prob, odds, bankroll, fraction=0.25):
    # "edge" = expected profit per $1 bet. 
    edge = my_prob * odds - 1
    # No edge? Don't bet.
    if edge <= 0:
        return 0
    # we use kelly's formula: the mathematically optimal fraction of your bankroll to wager
    kelly = (my_prob * odds - 1) / (odds - 1)
    # particularly quarter-kelly (25%) for safety - full Kelly is too aggressive and risks ruin
    return bankroll * kelly * fraction

# Only look at World Cup matches from 2018 and 2022
wc_matches = df[df["tournament"] == "FIFA World Cup"]
tournaments = {"2018": "2018-06-14", "2022": "2022-11-20"}

# Fixed seed so simulated odds are identical every run (reproducibility)
np.random.seed(42)
# We start with $1000 and see if the model can grow it
bankroll = 1000
initial_bankroll = bankroll
history = []

for year, cutoff in tournaments.items():
    # Build the model using only data from BEFORE the tournament
    elo, stats, avg = build_model(cutoff)
    matches = wc_matches[(wc_matches["date"] >= cutoff) & (wc_matches["date"] < str(int(year) + 1))]

    for _, row in matches.iterrows():
        home, away = row["home_team"], row["away_team"]

        # the model's probability estimates for this match
        w, d, l = predict(home, away, elo, stats, avg)

        # What the bookmaker would offer
        odds_w, odds_d, odds_l, market = simulate_market_odds(w, d, l)

        # Consider betting on all three outcomes - sometimes the value
        # is in the draw or the underdog, not just the favorite
        bets = [
            ("Home", w, odds_w),
            ("Draw", d, odds_d),
            ("Away", l, odds_l),
        ]

        # What actually happened in the real match
        if row["home_score"] > row["away_score"]:
            winner = "Home"
        elif row["home_score"] == row["away_score"]:
            winner = "Draw"
        else:
            winner = "Away"

        for outcome, my_prob, odds in bets:
            stake = kelly_bet(my_prob, odds, bankroll)
            if stake > 0:
                # Correct bet: win (stake × (odds - 1)). Wrong bet: lose the stake.
                if outcome == winner:
                    profit = stake * (odds - 1)
                else:
                    profit = -stake

                bankroll += profit
                history.append({
                    "Year": year,
                    "Match": f"{home} vs {away}",
                    "Bet": outcome,
                    "Stake": round(stake, 2),
                    "Odds": round(odds, 2),
                    "Result": "Win" if outcome == winner else "Loss",
                    "Profit": round(profit, 2),
                    "Bankroll": round(bankroll, 2),
                })

df_history = pd.DataFrame(history)
roi = (bankroll - initial_bankroll) / initial_bankroll

if __name__ == "__main__":
    print(f"Starting bankroll: ${initial_bankroll:.2f}")
    print(f"Final bankroll:    ${bankroll:.2f}")
    print(f"ROI:               {roi:.1%}")
    print(f"Total bets:        {len(history)}")
    print(f"\nBet history:")
    print(df_history.to_string(index=False))


