import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


# change as necessary
window = 20

def prepare_team_log(raw_df):
    """ 
    Prepares raw data frame
    Calculates possessions, pts allowed, win-loss record as of date
    """

    g = raw_df.copy()
    g['GAME_DATE'] = pd.to_datetime(g['GAME_DATE'])
    g['POSS'] = g['FGA'] + 0.44 * g['FTA'] - g['OREB'] + g['TOV']
    g['PTS_ALLOWED'] = g['PTS'] - g['PLUS_MINUS']

    # calculate WL record
    g['WINS'] = (g['WL'] == 'W').astype(int)
    g['WINS'] = g.groupby(['TEAM_ABBREVIATION'])['WINS'].cumsum()
    g['GAMES'] = g.groupby(['TEAM_ABBREVIATION'])['WINS'].cumcount()
    g['WL_PCT'] = g['WINS'] / (g['GAMES'] + 1)

    # self merge for opponent possessions and WL_pct
    opp = g[['GAME_ID', 'TEAM_ABBREVIATION', 'POSS', 'WL_PCT']].rename(columns={
        'TEAM_ABBREVIATION': 'OPPONENT',
        'POSS': 'OPP_POSS',
        'WL_PCT': 'OPP_WL_PCT'
    })

    g = g.merge(opp, on='GAME_ID')
    g = g[g['TEAM_ABBREVIATION'] != g['OPPONENT']].copy()

    return g


def get_team_stats(team, as_of_date, prepared_log, window=window):
    """
    Calculating ortng, drtng, pace, and counting stats averages/stdevs in provided time window
    """

    as_of = pd.Timestamp(as_of_date)

    mask = (prepared_log['TEAM_ABBREVIATION'] == team) & (prepared_log['GAME_DATE'] < as_of)
    games = prepared_log.loc[mask].sort_values('GAME_DATE').tail(window)

    if len(games) < 5:
        return None
    
    off_rating = (games['PTS'] / games['POSS'] * 100).mean()
    def_rating = (games['PTS_ALLOWED'] / games['OPP_POSS'] * 100).mean()
    pace = games['POSS'].mean()


    return {'ortg': float(off_rating),
            'drtg': float(def_rating),
            'pace': float(pace),
            'n': int(len(games)),
            'reb': float(np.mean(games['REB'])),
            'ast': float(np.mean(games['AST'])),
            'stl': float(np.mean(games['STL'])),
            'blk': float(np.mean(games['BLK'])),
            'tov': float(np.mean(games['TOV'])),
            'fgm': float(np.mean(games['FGM'])),
            'fga': float(np.mean(games['FGA'])),
            'std_reb': float(games['REB'].std()),
            'std_ast': float(games['AST'].std()),
            'std_stl': float(games['STL'].std()),
            'std_blk': float(games['BLK'].std()),
            'std_tov': float(games['TOV'].std()),
            'std_fgm': float(games['FGM'].std()),
            'std_fga': float(games['FGA'].std())
            }


def league_averages(prepared_log, as_of_date):
    """
    League-average ratings and pace
    """

    g = prepared_log[prepared_log['GAME_DATE'] < pd.Timestamp(as_of_date)]
    pace = g['POSS'].mean()
    ortg = (g['PTS'] / g['POSS'] * 100).mean()
    return {'pace': float(pace),
            'ortg': float(ortg)}


def expected_stats(team_r, opp_r, lg):
    """
    Team's expected points as calculated by points_per_100_possessions * pace / 100 where:
    points_per_100_possessions is calculated by league_average_offensive_rating * offensive_factor * defensive_factor
    offensive_factor is calculated by team_offensive_rating / league_average_offensive_rating
    defensive_factor is calculated by opponent_defensive_rating / league_average_offensive_rating
    all other counting stats are calculated by recent averages from get_team_ratings * (matchup pace / team pace)
    """

    matchup_pace = (team_r['pace'] + opp_r['pace']) / 2
    off_factor = team_r['ortg'] / lg['ortg']
    def_factor = opp_r['drtg'] / lg['ortg']
    pts_per_100 = lg['ortg'] * off_factor * def_factor

    team_pts = pts_per_100 * matchup_pace / 100
    team_reb = team_r['reb'] * (matchup_pace / team_r['pace'])
    team_ast = team_r['ast'] * (matchup_pace / team_r['pace'])
    team_stl = team_r['stl'] * (matchup_pace / team_r['pace'])
    team_blk = team_r['blk'] * (matchup_pace / team_r['pace'])
    team_tov = team_r['tov'] * (matchup_pace / team_r['pace'])
    team_fgm = team_r['fgm'] * (matchup_pace / team_r['pace'])
    team_fga = team_r['fga'] * (matchup_pace / team_r['pace'])

    return {
        'exp_pts': team_pts,
        'exp_reb': team_reb,
        'exp_ast': team_ast,
        'exp_stl': team_stl,
        'exp_blk': team_blk,
        'exp_tov': team_tov,
        'exp_fgm': team_fgm,
        'exp_fga': team_fga
    }


def simulate_game(home, away, as_of_date, prepared_log, n_sims=10000, home_edge=2.0, score_std=11.5, seed=42):
    rng = np.random.default_rng(seed)
    lg = league_averages(prepared_log, as_of_date)
    hr = get_team_stats(home, as_of_date, prepared_log)
    ar = get_team_stats(away, as_of_date, prepared_log)
    if hr is None or ar is None:
        return None
    
    stats_home = expected_stats(hr, ar, lg)
    stats_away = expected_stats(ar, hr, lg)

    pts_home = stats_home['exp_pts'] + home_edge
    pts_away = stats_away['exp_pts']

    home_pts = rng.normal(pts_home, score_std, n_sims)
    away_pts = rng.normal(pts_away, score_std, n_sims)

    stat_keys = ['reb', 'ast', 'stl', 'blk', 'tov', 'fgm', 'fga']
    home_sims = {'pts': home_pts}
    away_sims = {'pts': away_pts}

    for stat in stat_keys:
        home_sims[stat] = rng.normal(stats_home[f'exp_{stat}'], hr[f'std_{stat}'], n_sims)
        away_sims[stat] = rng.normal(stats_away[f'exp_{stat}'], ar[f'std_{stat}'], n_sims)
    
    score_board = {
        'home': home,
        'away': away,
        'pts_home': float(pts_home),
        'pts_away': float(pts_away),
        'home_win_prob': float((home_pts > away_pts).mean()),
        'exp_margin': float((home_pts - away_pts).mean()),
        'home_reb': float(home_sims['reb'].mean()),
        'away_reb': float(away_sims['reb'].mean()),
        'home_ast': float(home_sims['ast'].mean()),
        'away_ast': float(away_sims['ast'].mean()),
        'home_stl': float(home_sims['stl'].mean()),
        'away_stl': float(away_sims['stl'].mean()),
        'home_blk': float(home_sims['blk'].mean()),
        'away_blk': float(away_sims['blk'].mean()),
        'home_tov': float(home_sims['tov'].mean()),
        'away_tov': float(away_sims['tov'].mean()),
        'home_fg_pct': float((home_sims['fgm'] / home_sims['fga']).mean()),
        'away_fg_pct': float((away_sims['fgm'] / away_sims['fga']).mean()),
        'stats': {'home': hr,
                  'away': ar}
    }

    return {
        'scoreboard': score_board,
        'home_box': home_sims,
        'away_box': away_sims
    }


def get_player_stats(team, as_of_date, player_log, played_games=25, window_games=20, min_minutes=8.0, mode='as_played', included_players=None):
    """
    Retrieve player profiles for given team, as_of_date
    played_games will specify how many player games to account for in aggregating stats
    window_games will dictate the recently_played window
    """

    as_of = pd.Timestamp(as_of_date)
    p1 = player_log.copy()
    p1['GAME_DATE'] = pd.to_datetime(p1['GAME_DATE'])

    p1 = p1[(p1['TEAM_ABBREVIATION'] == team) &
            (p1['GAME_DATE'] < as_of) & 
            (p1['MIN'] > 1)]
        
    if p1.empty:
        return None

    # toggle default - active in recent window only
    recent_ids = (p1[['GAME_ID', 'GAME_DATE']].drop_duplicates().
                  sort_values('GAME_DATE').tail(window_games)['GAME_ID'])
        
    active_recent = set(
        p1[p1['GAME_ID'].isin(recent_ids)]
        .groupby('PLAYER_NAME')['MIN'].mean()
        .loc[lambda m: m>min_minutes].index)

    p1 = p1.sort_values('GAME_DATE')
    p1 = p1.groupby('PLAYER_NAME', group_keys=False).tail(played_games)

    agg = p1.groupby('PLAYER_NAME').agg(
        min_mean=('MIN', 'mean'),
        games=('GAME_ID', 'nunique'),
        pts_mean=('PTS', 'mean'),
        reb_mean=('REB', 'mean'),
        ast_mean=('AST', 'mean'),
        stl_mean=('STL', 'mean'),
        blk_mean=('BLK', 'mean'),
        fgm_mean=('FGM', 'mean'),
        fga_mean=('FGA', 'mean'),
        tov_mean=('TOV', 'mean')
    ).reset_index()

    # filter for less than 5 games since could be too noisy
    agg = agg[agg['games'] >= 5]

    if included_players is not None:
        agg = agg[agg['PLAYER_NAME'].isin(included_players)]

    elif mode == 'as_played':
        agg = agg[agg['PLAYER_NAME'].isin(active_recent)]

    elif mode == 'injury_free':
        pass

    else:
        raise ValueError("mode must be 'as_played' or 'injury_free'")
        
    if agg.empty:
        return None
        
    for s in agg.drop(columns=['PLAYER_NAME', 'games']).columns:
        tot = agg[s].sum()
        agg[f'{s}_share'] = agg[s] / tot if tot > 0 else 0.0

    return agg


def allocate_players(profiles, simulated_totals, scalar=75.0, seed=42):
    """
    Distribute simulated team totals across player totals via Dirichlet draws
    profile: DataFrame from get_player_stats
    team_totals: Dictionary mapping of total team stats -> pts, reb, ast, stl, blk, tov
    scalar: scales variance;
        higher -> closer to profile shares
        lower -> wider game-to-game variance
    """

    rng = np.random.default_rng(seed)
    players = profiles['PLAYER_NAME'].to_numpy()
    n_sims = len(simulated_totals['pts'])

    output_rows = []
    for stat, totals in simulated_totals.items():
        share_col = f"{stat.lower()}_mean_share"
        
        centers = profiles[share_col].to_numpy()
        alpha = centers * scalar
        
        draws = rng.dirichlet(alpha=alpha, size=n_sims)
        per_player = draws * totals[:, None]

        for i, name in enumerate(players):
            output_rows.append({
                'PLAYER_NAME': name,
                'stat': stat,
                'p50': float(np.median(per_player[:, i])),
                'p10': float(np.percentile(per_player[:, i], 10)),
                'p90': float(np.percentile(per_player[:, i], 90))
            })

    output_long = pd.DataFrame(output_rows)
    output_wide = output_long.pivot(index='PLAYER_NAME', columns='stat', values=['p50', 'p10', 'p90'])

    return output_wide


def run_backtest(prepared_log, player_log=None, start_date=None):
    games = prepared_log[prepared_log['GAME_DATE'] >= pd.Timestamp(start_date)]

    # filter for only "home games" POV
    games = games[games['MATCHUP'].str.contains('vs.')]
    games = games.sort_values('GAME_DATE')

    rows = []
    for idx, g in tqdm(games.iterrows(), total=len(games)):
        home, away = g['TEAM_ABBREVIATION'], g['OPPONENT']
        sim = simulate_game(home, away, prepared_log=prepared_log, as_of_date=g['GAME_DATE'])

        if sim is None:
            continue

        sb = sim['scoreboard']
        rows.append({
            'game_date': g['GAME_DATE'],
            'home': home,
            'away': away,
            'pred_prob': sb['home_win_prob'],
            'pred_margin': sb['exp_margin'],
            'actual_home_win': int(g['WL'] == 'W'),
            'actual_margin': g['PLUS_MINUS'],
            'home_WL_pct': g['WL_PCT'],
            'away_WL_pct': g['OPP_WL_PCT'],
            'pred_record': int(g['WL_PCT'] >= g['OPP_WL_PCT'])
        })

    return pd.DataFrame(rows)


def compute_metrics(df_backtest):
    brier_model = ((df_backtest['pred_prob'] - df_backtest['actual_home_win']) ** 2).mean()
    brier_home = ((0.55 - df_backtest['actual_home_win']) ** 2).mean()
    brier_better_record = ((df_backtest['pred_record'] - df_backtest['actual_home_win']) ** 2).mean()
    brier_coin_flip = ((0.5 - df_backtest['actual_home_win']) ** 2).mean()

    return {
        'brier_model': brier_model,
        'brier_home': brier_home,
        'brier_better_record': brier_better_record,
        'brier_coin_flip': brier_coin_flip
    }


def plot_calibration_curve(df_backtest, n_bins=10):
    intervals = pd.IntervalIndex.from_tuples([(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), 
                                              (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)])
    
    bins = pd.cut(df_backtest['pred_prob'], bins=intervals)

    c = df_backtest.copy()
    c['bins'] = bins

    df_curve = c.groupby('bins')[['pred_prob', 'actual_home_win', 'game_date']].agg({
        'pred_prob': 'mean',
        'actual_home_win': 'mean',
        'game_date': 'count'
    }).rename(columns={
        'pred_prob': 'mean_pred_prob',
        'actual_home_win': 'actual_win_pct',
        'game_date': 'num_preds'
    })

    fig, ax = plt.subplots(figsize=(12,6))
    ax.set_title("Calibration: Predicted Probabilities vs Observed Win Rate")

    ax.scatter(x=df_curve['mean_pred_prob'], y=df_curve['actual_win_pct'], s=df_curve['num_preds']*0.5, alpha=0.8)
    ax.axline((0,0), (1,1), color='darkorange', linestyle='--', label='Perfect Calibration')

    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Observed Win Rate')
    ax.legend()
    ax.grid(alpha=0.4)

    plt.show()