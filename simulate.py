import random
from poisson_model import predict_match, team_stats, avg_goals

groups = {
    "A": ["Mexico", "Czech Republic", "South Africa", "South Korea"],
    "B": ["Canada", "Switzerland", "Qatar", "Bosnia and Herzegovina"],
    "C": ["Brazil", "Morocco", "Scotland", "Haiti"],
    "D": ["United States", "Turkey", "Australia", "Paraguay"],
    "E": ["Germany", "Ecuador", "Ivory Coast", "Curaçao"],
    "F": ["Netherlands", "Japan", "Tunisia", "Sweden"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Uruguay", "Saudi Arabia", "Cape Verde"],
    "I": ["France", "Senegal", "Norway", "Iraq"],
    "J": ["Argentina", "Austria", "Algeria", "Jordan"],
    "K": ["Portugal", "Colombia", "DR Congo", "Uzbekistan"],
    "L": ["England", "Croatia", "Panama", "Ghana"],
}

# Produces a random result (win/draw/loss) for one match between two teams
def simulate_match(team1, team2):
    exp1, exp2, Pwin, Pdraw, Ploss = predict_match(team1, team2, team_stats, avg_goals)

    r = random.random()

    if (r < Pwin):
        return team1, team2
    elif r < Pwin + Pdraw:
        return None, None
    else:
        return team2, team1
    
# Plays 6 matches in a group (4 teams, each team plays every other team once)
def simulate_group(teams):
    points = {team: 0 for team in teams}
    goals_scored = {team: 0 for team in teams}
    goals_conceded = {team: 0 for team in teams}

    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            winner, loser = simulate_match(teams[i], teams[j])

            if winner is None:
                points[teams[i]] += 1
                points[teams[j]] += 1
            else:
                points[winner] += 3
    
    standings = sorted(points.items(), key=lambda x: x[1], reverse=True)
    return standings

# runs all 12 groups and picks who advances
def simulate_all_groups(groups):
    first = []
    second = []
    third = []

    for name, teams in groups.items():
        standings = simulate_group(teams)
        first.append(standings[0][0])
        second.append(standings[1][0])
        third.append((standings[2][0], standings[2][1]))

    third.sort(key=lambda x: x[1], reverse=True)
    # gets the top 8 third-place teams out of 12
    best_third = [team for team, pts in third[:8]]

    advancing = first + second + best_third
    return advancing
    
# Knockout bracket function, simulate_match but no draws allowed
def simulate_knockout(team1, team2):
    winner, loser = simulate_match(team1, team2)

    if winner is None:
        exp1, exp2, win, draw, loss = predict_match(team1, team2, team_stats, avg_goals)
        if random.random() < win / (win + loss):
            winner = team1
        else:
            winner = team2

    return winner

# Runs all 12 groups, shuffling them into a knockout bracket and playing rounds until
# a winner is returned
def simulate_tournament(groups):
    advancing = simulate_all_groups(groups)

    # randomises the bracket seeding (may need to revise since FIFA has a fixed bracket structure,)
    random.shuffle(advancing)

    # halves the field each time
    round_teams = advancing
    while len(round_teams) > 1:
        next_round = []
        for i in range(0, len(round_teams), 2):
            winner = simulate_knockout(round_teams[i], round_teams[i + 1])
            next_round.append(winner)
        round_teams = next_round
    
    return round_teams[0]

n = 100000
wins = {}

for _ in range(n):
    champion = simulate_tournament(groups)
    wins[champion] = wins.get(champion, 0) + 1

for team, count in sorted(wins.items(), key=lambda x: x[1], reverse=True):
    print(f"{team:25s} {count/n:.1%}")
