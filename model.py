import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

print("--- Step 1: Loading Data ---")
train_df = pd.read_csv('train.csv')
test_df  = pd.read_csv('test.csv')

target_col = 'demand'
index_col  = 'Index'

print("--- Step 2: Extracting Time Features ---")
for df in [train_df, test_df]:
    df['timestamp']      = pd.to_datetime(df['timestamp'], errors='coerce')
    df['hour']           = df['timestamp'].dt.hour
    df['day_of_week']    = df['timestamp'].dt.dayofweek
    df['month']          = df['timestamp'].dt.month
    df['quarter']        = df['timestamp'].dt.quarter
    df['day_of_year']    = df['timestamp'].dt.dayofyear
    df['week_of_year']   = df['timestamp'].dt.isocalendar().week.astype(int)
    df['is_weekend']     = (df['day_of_week'] >= 5).astype(int)
    df['is_month_end']   = df['timestamp'].dt.is_month_end.astype(int)
    df['is_month_start'] = df['timestamp'].dt.is_month_start.astype(int)

    # Domain-aware peak flags
    df['is_morning_rush'] = df['hour'].between(7, 9).astype(int)
    df['is_evening_rush'] = df['hour'].between(17, 19).astype(int)
    df['is_night']        = df['hour'].between(0, 5).astype(int)
    df['is_peak_hour']    = (df['is_morning_rush'] | df['is_evening_rush']).astype(int)

    # Interaction
    df['hour_day_interact']  = df['hour'] * 10 + df['day_of_week']
    df['hour_week_interact'] = df['hour'] * 100 + df['week_of_year']

    # Cyclical encodings
    df['hour_sin']  = np.sin(2 * np.pi * df['hour']        / 24.0)
    df['hour_cos']  = np.cos(2 * np.pi * df['hour']        / 24.0)
    df['day_sin']   = np.sin(2 * np.pi * df['day_of_week'] / 7.0)
    df['day_cos']   = np.cos(2 * np.pi * df['day_of_week'] / 7.0)
    df['month_sin'] = np.sin(2 * np.pi * df['month']       / 12.0)
    df['month_cos'] = np.cos(2 * np.pi * df['month']       / 12.0)

print("--- Step 3: Categorical & Frequency Encoding ---")
cat_cols = ['geohash', 'RoadType', 'Weather', 'Landmarks', 'LargeVehicles']

for col in cat_cols:
    train_df[col] = train_df[col].astype(str)
    test_df[col]  = test_df[col].astype(str)

    freq_map = pd.concat([train_df[col], test_df[col]], axis=0).value_counts().to_dict()
    train_df[f'{col}_freq'] = train_df[col].map(freq_map)
    test_df[f'{col}_freq']  = test_df[col].map(freq_map)

for col in cat_cols:
    le = LabelEncoder()
    le.fit(pd.concat([train_df[col], test_df[col]], axis=0))
    train_df[col] = le.transform(train_df[col])
    test_df[col]  = le.transform(test_df[col])

ignore_cols = ['timestamp', target_col, index_col]
features    = [col for col in train_df.columns if col not in ignore_cols]

X      = train_df[features].copy()
y      = np.log1p(train_df[target_col])
X_test = test_df[features].copy()

# Initialize OOF target encoding columns
target_enc_cols = ['geohash', 'RoadType', 'Weather', 'Landmarks']
for col in target_enc_cols:
    for stat in ['mean', 'std', 'median', 'count']:
        X[f'{col}_te_{stat}']      = 0.0
        X_test[f'{col}_te_{stat}'] = 0.0

print("--- Step 4: Cross-Validation & Modeling ---")
kf = KFold(n_splits=5, shuffle=True, random_state=42)

lgb_params = {
    'n_estimators':      5000,
    'learning_rate':     0.012,
    'num_leaves':        144,
    'max_depth':         10,
    'subsample':         0.80,
    'colsample_bytree':  0.75,
    'min_child_samples': 30,
    'reg_alpha':         0.1,
    'reg_lambda':        1.0,
    'random_state': 42, 'n_jobs': -1, 'verbosity': -1
}

cat_params = {
    'iterations':    5000,
    'learning_rate': 0.015,
    'depth':         8,
    'eval_metric':   'RMSE',
    'random_seed':   42,
    'verbose':       False,
    'task_type':     'CPU'
}

xgb_params = {
    'n_estimators':      5000,
    'learning_rate':     0.015,
    'max_depth':         8,
    'subsample':         0.80,
    'colsample_bytree':  0.75,
    'min_child_weight':  30,
    'reg_alpha':         0.1,
    'reg_lambda':        1.0,
    'tree_method':       'hist',
    'random_state':      42,
    'n_jobs':            -1,
    'eval_metric':       'rmse'
}

lgb_test_preds = np.zeros(len(X_test))
cat_test_preds = np.zeros(len(X_test))
xgb_test_preds = np.zeros(len(X_test))

oof_lgb = np.zeros(len(X))
oof_cat = np.zeros(len(X))
oof_xgb = np.zeros(len(X))

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    print(f"-> Processing Fold {fold + 1}/5 ...")

    X_train, y_train = X.iloc[train_idx].copy(), y.iloc[train_idx]
    X_val,   y_val   = X.iloc[val_idx].copy(),   y.iloc[val_idx]
    X_test_fold      = X_test.copy()

    # Leak-free target encoding (mean, std, median, count)
    for col in target_enc_cols:
        fold_df       = X_train.copy()
        fold_df['_y'] = y_train.values

        agg = fold_df.groupby(col)['_y'].agg(['mean', 'std', 'median', 'count'])
        agg.columns = [f'{col}_te_{s}' for s in ['mean', 'std', 'median', 'count']]

        for stat in ['mean', 'std', 'median', 'count']:
            col_name = f'{col}_te_{stat}'
            m = agg[col_name].to_dict()
            X_train[col_name]     = X_train[col].map(m).fillna(0)
            X_val[col_name]       = X_val[col].map(m).fillna(0)
            X_test_fold[col_name] = X_test_fold[col].map(m).fillna(0)

    # ── LightGBM ──
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    oof_lgb[val_idx]  = lgb_model.predict(X_val)
    lgb_test_preds   += lgb_model.predict(X_test_fold) / kf.n_splits

    # ── CatBoost ──
    cat_model = CatBoostRegressor(**cat_params)
    cat_model.fit(X_train, y_train,
                  eval_set=(X_val, y_val),
                  early_stopping_rounds=150)
    oof_cat[val_idx]  = cat_model.predict(X_val)
    cat_test_preds   += cat_model.predict(X_test_fold) / kf.n_splits

    # ── XGBoost ──
    xgb_model = xgb.XGBRegressor(**xgb_params, early_stopping_rounds=150)
    xgb_model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)],
                  verbose=False)
    oof_xgb[val_idx]  = xgb_model.predict(X_val)
    xgb_test_preds   += xgb_model.predict(X_test_fold) / kf.n_splits

print("--- Step 5: Stacking Meta-Learner ---")
oof_stack  = np.column_stack([oof_lgb,        oof_cat,        oof_xgb])
test_stack = np.column_stack([lgb_test_preds, cat_test_preds, xgb_test_preds])

meta = Ridge(alpha=1.0)
meta.fit(oof_stack, y)
print(f"   Weights — LGB: {meta.coef_[0]:.3f}, CAT: {meta.coef_[1]:.3f}, XGB: {meta.coef_[2]:.3f}")

blended_log_predictions = meta.predict(test_stack)
oof_rmse = np.sqrt(mean_squared_error(y, meta.predict(oof_stack)))
print(f"   OOF RMSE (log scale): {oof_rmse:.5f}")

print("--- Step 6: Post-processing & Export ---")
final_predictions = np.expm1(blended_log_predictions)
final_predictions = np.maximum(final_predictions, 0)

submission = pd.DataFrame({
    index_col:  test_df[index_col],
    target_col: final_predictions
})

# Verify format matches sample submission
try:
    sample = pd.read_csv('sample_submission.csv')
    assert list(submission.columns) == list(sample.columns), "Column mismatch!"
    assert len(submission) == len(sample), f"Row count mismatch: got {len(submission)}, expected {len(sample)}"
    print("   Format check PASSED — columns and row count match sample_submission.csv")
except Exception as e:
    print(f"   WARNING: {e}")

submission.to_csv('my-submission.csv', index=False)
print(f"\n[COMPLETE] Saved to 'my-submission.csv'")
print(f"Predictions — min: {final_predictions.min():.2f}, max: {final_predictions.max():.2f}, mean: {final_predictions.mean():.2f}")