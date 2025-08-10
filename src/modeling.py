from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report, confusion_matrix, r2_score, mean_squared_error
import numpy as np

def train_models(df):
    model_df = df.copy()
    features = []

    if 'size' in model_df.columns:
        features.append('size')
    if 'leverage' in model_df.columns:
        features.append('leverage')

    le = LabelEncoder()
    model_df['sentiment_encoded'] = le.fit_transform(model_df['sentiment'].astype(str))
    features.append('sentiment_encoded')

    model_df = model_df.dropna(subset=['profitable'])
    X = model_df[features].fillna(0)
    y = model_df['profitable']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    clf_report = classification_report(y_test, y_pred)
    conf_mat = confusion_matrix(y_test, y_pred)

    # Regression to predict closedPnL
    reg_df = model_df.dropna(subset=['closedPnL'])
    Xr = reg_df[features].fillna(0)
    yr = reg_df['closedPnL']
    Xr_scaled = scaler.fit_transform(Xr)

    Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr_scaled, yr, test_size=0.2, random_state=42)
    reg = LinearRegression()
    reg.fit(Xr_train, yr_train)
    yr_pred = reg.predict(Xr_test)
    r2 = r2_score(yr_test, yr_pred)
    rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))

    reg_metrics = {'R2': r2, 'RMSE': rmse}

    return clf_report, conf_mat, reg_metrics
