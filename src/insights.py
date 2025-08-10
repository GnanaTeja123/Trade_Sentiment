import pandas as pd
from scipy import stats

def generate_insights(df, classifier_report=None):
    lines = []
    lines.append(f"Total trades analyzed: {len(df)}")

    pivot = df.groupby('sentiment')['closedPnL'].agg(['mean','median','count']).sort_values('mean', ascending=False)
    lines.append(f"Top sentiment by average PnL: {pivot.index[0]} (avg PnL = {pivot['mean'].iloc[0]:.2f})")
    lines.append(f"Bottom sentiment by average PnL: {pivot.index[-1]} (avg PnL = {pivot['mean'].iloc[-1]:.2f})")

    if 'leverage' in df.columns:
        lev_by_sent = df.groupby('sentiment')['leverage'].mean().sort_values(ascending=False)
        lines.append(f"Sentiment with highest avg leverage: {lev_by_sent.index[0]} (avg lev = {lev_by_sent.iloc[0]:.2f})")

    if 'hour' in df.columns:
        hour_best = df.groupby('hour')['closedPnL'].mean().idxmax()
        lines.append(f"Hour of day with highest avg PnL: {int(hour_best)}")

    # T-test Fear vs Greed
    if set(['Fear','Greed']).issubset(set(df['sentiment'].unique())):
        tstat, pval = stats.ttest_ind(
            df.loc[df['sentiment']=='Fear','closedPnL'].dropna(),
            df.loc[df['sentiment']=='Greed','closedPnL'].dropna(),
            equal_var=False)
        lines.append(f"T-test Fear vs Greed PnL: t={tstat:.3f}, p={pval:.3e}")
        if pval < 0.05:
            lines.append("=> Mean PnL difference between Fear and Greed is statistically significant (p < 0.05).")
        else:
            lines.append("=> No significant difference between Fear and Greed PnL (p >= 0.05).")
    else:
        lines.append("Not enough Fear & Greed sentiment data for t-test.")

    if classifier_report:
        lines.append("Classification model (profitable trade) summary:")
        lines.append(classifier_report)

    return "\n".join(lines)
