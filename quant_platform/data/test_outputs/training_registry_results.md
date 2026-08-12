# Training Registry Results

Run:
- Command: `python3 -m quant_platform.training.train_models --tickers AAPL --lookback-days 200 --horizon 5`
- Date: 2026-08-13

## Outcome
- Training completed for `AAPL`.
- Data fetch fell back to synthetic data because the live fetch path returned `"['Close'] not in index"`.
- Saved registry version: `20260812T211124`
- CV RMSE: `0.032477103202970634`
- Reload check: `load_model('AAPL')` returned an `XGBRegressor` and metadata with the same ticker/version.

## Registry Flow
```mermaid
flowchart TD
    A[train_models.py] --> B[fetch_price_data / validate_price_data]
    B -->|fetch failure| C[synthetic fallback]
    B -->|success| D[engineer_features]
    C --> D[engineer_features]
    D --> E[search_best_params]
    E --> F[fit final XGBRegressor]
    F --> G[save_model]
    G --> H[data/models/AAPL/<version>/model.joblib]
    G --> I[data/models/AAPL/<version>/metadata.json]
    G --> J[data/models/AAPL/latest.json]
    J --> K[load_model('AAPL') reload check]
```

## Verification
- `latest.json` points to `20260812T211124`.
- Reloaded metadata reports:
  - ticker: `AAPL`
  - version: `20260812T211124`
  - cv_rmse_mean: `0.032477103202970634`
