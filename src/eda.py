import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set(style="whitegrid")

def run_eda(df, output_dir=None, show_plots=False):
    # 4.1 Sentiment distribution
    plt.figure(figsize=(8,4))
    sns.countplot(y='sentiment', data=df, order=df['sentiment'].value_counts().index)
    plt.title("Sentiment Distribution (counts)")
    if output_dir:
        plt.savefig(f"{output_dir}/sentiment_distribution.png")
    if show_plots:
        plt.show()
    plt.close()

    # 4.2 PnL boxplot by sentiment
    plt.figure(figsize=(10,5))
    order = df.groupby('sentiment')['closedPnL'].median().sort_values().index
    sns.boxplot(x='sentiment', y='closedPnL', data=df, showfliers=False, order=order)
    plt.title("PnL Distribution by Sentiment (fliers removed)")
    plt.xticks(rotation=45)
    if output_dir:
        plt.savefig(f"{output_dir}/pnl_boxplot_by_sentiment.png")
    if show_plots:
        plt.show()
    plt.close()

    # 4.3 Violin plot trade size by sentiment
    if 'size' in df.columns:
        plt.figure(figsize=(10,5))
        sns.violinplot(x='sentiment', y='size', data=df, inner='quartile')
        plt.title("Trade Size Distribution by Sentiment")
        plt.xticks(rotation=45)
        if output_dir:
            plt.savefig(f"{output_dir}/trade_size_violin.png")
        if show_plots:
            plt.show()
        plt.close()

    # 4.4 Leverage boxplot by sentiment
    if 'leverage' in df.columns:
        plt.figure(figsize=(10,5))
        sns.boxplot(x='sentiment', y='leverage', data=df, showfliers=False)
        plt.title("Leverage by Sentiment")
        plt.xticks(rotation=45)
        if output_dir:
            plt.savefig(f"{output_dir}/leverage_boxplot.png")
        if show_plots:
            plt.show()
        plt.close()

    # 4.5 Scatter size vs PnL colored by sentiment
    if 'size' in df.columns:
        plt.figure(figsize=(10,6))
        sns.scatterplot(x='size', y='closedPnL', hue='sentiment', data=df, alpha=0.5, linewidth=0)
        plt.title("Trade Size vs PnL by Sentiment")
        plt.xscale('symlog')
        if output_dir:
            plt.savefig(f"{output_dir}/size_vs_pnl_scatter.png")
        if show_plots:
            plt.show()
        plt.close()

    # 4.6 Time-series: daily average PnL per sentiment
    daily_avg = df.groupby(['date','sentiment'])['closedPnL'].mean().reset_index()
    plt.figure(figsize=(12,5))
    for s in daily_avg['sentiment'].unique():
        subset = daily_avg[daily_avg['sentiment']==s]
        plt.plot(subset['date'], subset['closedPnL'], label=s, alpha=0.8)
    plt.legend(loc='best')
    plt.title("Daily Average PnL by Sentiment (time series)")
    plt.ylabel("Avg closedPnL")
    plt.xlabel("Date")
    if output_dir:
        plt.savefig(f"{output_dir}/daily_avg_pnl_by_sentiment.png")
    if show_plots:
        plt.show()
    plt.close()

    # 4.7 Rolling & cumulative PnL (overall)
    df_sorted = df.sort_values('time')
    df_sorted['pnl_rolling_7d'] = df_sorted.set_index('time')['closedPnL'].rolling('7D').mean().values
    plt.figure(figsize=(12,5))
    plt.plot(df_sorted['time'], df_sorted['pnl_rolling_7d'], label='7D rolling avg PnL')
    plt.title("7-Day Rolling Average PnL")
    plt.xlabel("Time")
    plt.ylabel("PnL")
    if output_dir:
        plt.savefig(f"{output_dir}/rolling_7d_pnl.png")
    if show_plots:
        plt.show()
    plt.close()

    # 4.8 Heatmap: avg PnL by hour and sentiment
    if 'hour' in df.columns:
        heat = df.pivot_table(index='hour', columns='sentiment', values='closedPnL', aggfunc='mean')
        plt.figure(figsize=(12,6))
        sns.heatmap(heat, annot=True, fmt=".2f", cmap='RdYlBu_r', center=0)
        plt.title("Average closedPnL by Hour and Sentiment")
        if output_dir:
            plt.savefig(f"{output_dir}/heatmap_pnl_hour_sentiment.png")
        if show_plots:
            plt.show()
        plt.close()

    # 4.9 Pairplot sample
    sample_cols = []
    if 'closedPnL' in df.columns:
        sample_cols.append('closedPnL')
    if 'size' in df.columns:
        sample_cols.append('size')
    if 'leverage' in df.columns:
        sample_cols.append('leverage')

    if len(sample_cols) >= 2:
        sns.pairplot(df[sample_cols + ['sentiment']].sample(min(2000, len(df))), hue='sentiment', corner=True)
        plt.suptitle("Pairplot (sample)", y=1.02)
        if output_dir:
            plt.savefig(f"{output_dir}/pairplot_sample.png")
        if show_plots:
            plt.show()
        plt.close()
