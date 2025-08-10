import pandas as pd

def preprocess_and_merge(historical_df, sentiment_df):
    # Timestamp detection
    time_col = None
    for c in ['time', 'Timestamp IST', 'Timestamp', 'Timestamp_IST']:
        if c in historical_df.columns:
            time_col = c
            break
    if time_col is None:
        raise ValueError("Couldn't find a timestamp column in historical_data.csv. Rename timestamp to 'time' or 'Timestamp IST'.")

    historical_df['time'] = pd.to_datetime(historical_df[time_col], errors='coerce')
    historical_df = historical_df.dropna(subset=['time']).reset_index(drop=True)

    # Standardize closedPnL column
    if 'closedPnL' not in historical_df.columns and 'Closed PnL' in historical_df.columns:
        historical_df.rename(columns={'Closed PnL': 'closedPnL'}, inplace=True)

    # Standardize size column
    for size_col in ['size', 'Size USD', 'Size', 'Size_USD']:
        if size_col in historical_df.columns:
            historical_df.rename(columns={size_col:'size'}, inplace=True)
            break

    # Standardize leverage column
    for lev_col in ['leverage', 'Leverage']:
        if lev_col in historical_df.columns:
            historical_df.rename(columns={lev_col:'leverage'}, inplace=True)
            break

    # Coerce numeric columns
    historical_df['closedPnL'] = pd.to_numeric(historical_df['closedPnL'], errors='coerce')
    if 'size' in historical_df.columns:
        historical_df['size'] = pd.to_numeric(historical_df['size'], errors='coerce')
    if 'leverage' in historical_df.columns:
        historical_df['leverage'] = pd.to_numeric(historical_df['leverage'], errors='coerce')

    # Sentiment date col detection
    sent_col = None
    for c in ['classification','Classification','Classification ' ,'Classification']:
        if c in sentiment_df.columns:
            sent_col = c
            break

    if 'date' in sentiment_df.columns:
        date_col = 'date'
    elif 'Date' in sentiment_df.columns:
        date_col = 'Date'
    else:
        if 'timestamp' in sentiment_df.columns:
            sentiment_df['Date'] = pd.to_datetime(sentiment_df['timestamp'], unit='s')
            date_col = 'Date'
        else:
            raise ValueError("Couldn't find date column in fear_greed_index.csv")

    sentiment_df['Date'] = pd.to_datetime(sentiment_df[date_col], errors='coerce')

    if sent_col is None:
        if 'classification' in sentiment_df.columns:
            sent_col = 'classification'
        elif 'Classification' in sentiment_df.columns:
            sent_col = 'Classification'
        else:
            raise ValueError("Couldn't find classification column in fear_greed_index.csv")

    sentiment_df.rename(columns={sent_col:'sentiment'}, inplace=True)

    # Merge on date only
    historical_df['date_only'] = historical_df['time'].dt.date
    sentiment_df['date_only'] = sentiment_df['Date'].dt.date

    merged = pd.merge(historical_df, sentiment_df[['date_only','sentiment']], on='date_only', how='left')

    # Fill missing sentiment
    merged['sentiment'] = merged['sentiment'].fillna('Unknown')
    merged['hour'] = merged['time'].dt.hour
    merged['date'] = pd.to_datetime(merged['date_only'])
    merged['profitable'] = (merged['closedPnL'] > 0).astype(int)

    return merged