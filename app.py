import streamlit as st
import pandas as pd
import random
from poisson_model import predict_match, team_stats, avg_goals
from simulate import groups, simulate_tournament

st.set_page_config(page_title="World Cup 2026 Predictor", layout="wide")
st.title("2026 FIFA World Cup Predictor")

tab1, tab2 = st.tabs(["Tournament Simulation", "Head-to-Head"])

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
