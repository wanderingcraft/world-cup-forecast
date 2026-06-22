import streamlit as st
import pandas as pd
import random
from poisson_model import predict_match, team_stats, avg_goals
from simulate import groups, simulate_tournament

st.set_page_config(page_title="World Cup 2026 Predictor", layout="wide")
st.title("2026 FIFA World Cup Predictor")

tab1, tab2, tab3, tab4 = st.tabs(["Tournament Simulation", "Head-to-Head", "Backtest", "Betting Strategy"])

with tab1:
    n = st.slider("Number of simulations", 1000, 100000, 10000, step=1000)

    if st.button("Run Simulation"):
        wins = {}
        for _ in range(n):
            champion = simulate_tournament(groups)
            wins[champion] = wins.get(champion, 0) + 1

        results = pd.DataFrame(
            [(team, count / n) for team, count in sorted(wins.items(), key=lambda x: x[1], reverse=True)],
            columns=["Team", "Win Probability"]
        )

        top = results[results["Win Probability"] >= 0.001]

        st.bar_chart(top.set_index("Team")["Win Probability"])
        st.dataframe(top.style.format({"Win Probability": "{:.2%}"}))
        st.caption(f"{len(results) - len(top)} other teams had < 0.1% probability")


with tab2:
    teams = sorted(team_stats.keys())
    col1, col2 = st.columns(2)
    with col1:
        team1 = st.selectbox("Team 1", teams, index=teams.index("Argentina"))
    with col2:
        team2 = st.selectbox("Team 2", teams, index=teams.index("France"))

    if team1 != team2:
        g1, g2, w, d, l = predict_match(team1, team2, team_stats, avg_goals)
        st.subheader(f"{team1} vs {team2}")
        c1, c2, c3 = st.columns(3)
        c1.metric(f"{team1} Win", f"{w:.1%}")
        c2.metric("Draw", f"{d:.1%}")
        c3.metric(f"{team2} Win", f"{l:.1%}")
        st.caption(f"Expected goals: {team1} {g1:.2f} - {g2:.2f} {team2}")

with tab3:
    st.subheader("Model Backtesting: 2018 & 2022 World Cups")

    from backtest import build_model, df
    import numpy as np
    from scipy.stats import poisson

    blend = st.slider("Poisson / Elo blend", 0.0, 1.0, 0.4, step=0.1,
                       help="0.0 = pure Elo, 1.0 = pure Poisson",
                       key="backtest_blend")

    def predict_tuned(team1, team2, elo, stats, avg_goals, blend):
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
            g1 = blend * pg1 + (1 - blend) * avg_goals * scale
            g2 = blend * pg2 + (1 - blend) * avg_goals / scale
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
    tournaments = {"2018": "2018-06-14", "2022": "2022-11-20"}

    all_results = []
    for year, cutoff in tournaments.items():
        elo, stats, avg = build_model(cutoff)
        matches = wc_matches[(wc_matches["date"] >= cutoff) & (wc_matches["date"] < str(int(year) + 1))]
        for _, row in matches.iterrows():
            home, away = row["home_team"], row["away_team"]
            w, d, l = predict_tuned(home, away, elo, stats, avg, blend)
            if row["home_score"] > row["away_score"]:
                actual = [1, 0, 0]
                result = "Home Win"
            elif row["home_score"] == row["away_score"]:
                actual = [0, 1, 0]
                result = "Draw"
            else:
                actual = [0, 0, 1]
                result = "Away Win"
            brier = sum((p - a) ** 2 for p, a in zip([w, d, l], actual))
            all_results.append({
                "Year": year,
                "Match": f"{home} vs {away}",
                "Pred W": f"{w:.0%}",
                "Pred D": f"{d:.0%}",
                "Pred L": f"{l:.0%}",
                "Result": result,
                "Brier": round(brier, 3),
            })

    results_df = pd.DataFrame(all_results)
    avg_brier = results_df["Brier"].mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("Average Brier Score", f"{avg_brier:.4f}")
    col2.metric("Matches Tested", len(results_df))
    col3.metric("vs Random Baseline", f"{0.6667 - avg_brier:.4f} better")

    st.bar_chart(results_df.groupby("Year")["Brier"].mean())
    st.dataframe(results_df, use_container_width=True)

with tab4:
    st.subheader("Simulated Betting Strategy: Kelly Criterion")

    from betting import simulate_market_odds

    kelly_frac = st.slider("Kelly fraction", 0.1, 1.0, 0.25, step=0.05,
                            help="0.25 = quarter Kelly (conservative), 1.0 = full Kelly (aggressive)",
                            key="kelly_frac")
    blend_bet = st.slider("Poisson / Elo blend", 0.0, 1.0, 0.4, step=0.1,
                           help="0.0 = pure Elo, 1.0 = pure Poisson",
                           key="betting_blend")

    np.random.seed(42)
    bank = 1000
    init_bank = bank
    hist = []

    for year, cutoff in tournaments.items():
        elo, stats, avg = build_model(cutoff)
        matches = wc_matches[(wc_matches["date"] >= cutoff) & (wc_matches["date"] < str(int(year) + 1))]
        for _, row in matches.iterrows():
            home, away = row["home_team"], row["away_team"]
            w, d, l = predict_tuned(home, away, elo, stats, avg, blend_bet)
            odds_w, odds_d, odds_l, market = simulate_market_odds(w, d, l)
            bets = [("Home", w, odds_w), ("Draw", d, odds_d), ("Away", l, odds_l)]
            if row["home_score"] > row["away_score"]:
                winner = "Home"
            elif row["home_score"] == row["away_score"]:
                winner = "Draw"
            else:
                winner = "Away"
            for outcome, my_prob, odds in bets:
                edge = my_prob * odds - 1
                if edge <= 0:
                    continue
                kelly = (my_prob * odds - 1) / (odds - 1)
                stake = bank * kelly * kelly_frac
                if outcome == winner:
                    profit = stake * (odds - 1)
                else:
                    profit = -stake
                bank += profit
                hist.append({
                    "Year": year,
                    "Match": f"{home} vs {away}",
                    "Bet": outcome,
                    "Stake": round(stake, 2),
                    "Odds": round(odds, 2),
                    "Result": "Win" if outcome == winner else "Loss",
                    "Profit": round(profit, 2),
                    "Bankroll": round(bank, 2),
                })

    hist_df = pd.DataFrame(hist)
    final_roi = (bank - init_bank) / init_bank

    col1, col2, col3 = st.columns(3)
    col1.metric("Starting Bankroll", f"${init_bank:,.0f}")
    col2.metric("Final Bankroll", f"${bank:,.2f}")
    col3.metric("ROI", f"{final_roi:.1%}")

    st.line_chart(hist_df.set_index(hist_df.index)["Bankroll"])
    st.dataframe(hist_df, use_container_width=True)
