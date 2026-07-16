import os
import sys
import numpy as np
import pandas as pd
import clickhouse_connect
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tabpfn import TabPFNRegressor

CH_HOST = os.environ.get("CH_HOST", "localhost")
CH_PORT = int(os.environ.get("CH_PORT", "8123"))
CH_USER = os.environ.get("CH_USER", "clickhouse")
CH_PASSWORD = os.environ.get("CH_PASSWORD", "")
CH_DATABASE = os.environ.get("CH_DATABASE", "energy_marts_marts")
TABLE = os.environ.get("CH_TABLE", "mart_flexibility_signals")
TARGET = os.environ.get("TARGET_COLUMN")
ROW_LIMIT = int(os.environ.get("ROW_LIMIT", "10000"))
TEST_SIZE = float(os.environ.get("TEST_SIZE", "0.2"))


def main():
    print(f"Connecting to ClickHouse at {CH_HOST}:{CH_PORT} as {CH_USER} ...")
    client = clickhouse_connect.get_client(
        host=CH_HOST, port=CH_PORT, username=CH_USER, password=CH_PASSWORD
    )

    print(f"Describing {CH_DATABASE}.{TABLE} ...")
    schema = client.query_df(f"DESCRIBE TABLE {CH_DATABASE}.{TABLE}")
    print(schema[["name", "type"]].to_string(index=False))

    if not TARGET:
        print(
            "\nNo TARGET_COLUMN set. Pick a numeric column from the list above and "
            "re-run with -e TARGET_COLUMN=<column_name>."
        )
        sys.exit(0)

    if TARGET not in schema["name"].values:
        print(f"ERROR: '{TARGET}' not found in table columns.")
        sys.exit(1)

    print(f"\nFetching up to {ROW_LIMIT} rows ...")
    df = client.query_df(f"SELECT * FROM {CH_DATABASE}.{TABLE} LIMIT {ROW_LIMIT}")
    print(f"Fetched {len(df)} rows, {len(df.columns)} columns.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if TARGET not in numeric_cols:
        print(f"ERROR: target column '{TARGET}' is not numeric.")
        sys.exit(1)

    feature_cols = [c for c in numeric_cols if c != TARGET]
    if not feature_cols:
        print("ERROR: no numeric feature columns found besides the target.")
        sys.exit(1)

    print(f"Using {len(feature_cols)} numeric features: {feature_cols}")

    df = df.dropna(subset=[TARGET])
    X = df[feature_cols].fillna(df[feature_cols].median())
    y = df[TARGET].values

    if len(X) > 10000:
        print("Note: TabPFN performs best under ~10k rows; sampling down to 10k.")
        X = X.sample(10000, random_state=42)
        y = df.loc[X.index, TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42
    )

    print(f"\nTraining TabPFN regressor on {len(X_train)} rows, testing on {len(X_test)} rows ...")
    model = TabPFNRegressor()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    print("\n=== Results ===")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R^2:  {r2:.4f}")

    results = pd.DataFrame({"actual": y_test, "predicted": preds})
    print("\nSample predictions:")
    print(results.head(15).to_string(index=False))

    out_dir = "/app/output"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "predictions.csv")
    results.to_csv(out_path, index=False)
    print(f"\nFull predictions saved to {out_path}")


if __name__ == "__main__":
    main()
