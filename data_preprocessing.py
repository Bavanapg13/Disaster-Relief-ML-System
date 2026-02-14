import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_preprocess(csv_path: str,
                        target_column: str | None = None) -> tuple:
    """Load CSV and perform basic preprocessing.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file containing the data.
    target_column : str | None, optional
        Name of the column to use as the response/label. If None, the
        function will look for a column called ``target`` or ``label`` and
        use it if exactly one match exists. Otherwise an error is raised.

    Returns
    -------
    X_scaled : np.ndarray
        Standard-scaled features.
    y_encoded : np.ndarray
        Label-encoded target values.
    label_encoder : sklearn.preprocessing.LabelEncoder
        Fitted label encoder (useful for inverse transform).
    scaler : sklearn.preprocessing.StandardScaler
        Fitted scaler for features.
    feature_names : list[str]
        Names of the columns used as features.
    """

    df = pd.read_csv(csv_path)
    # determine target column if not provided
    if target_column is None:
        candidates = [c for c in df.columns if c.lower() in ("target", "label")]
        if len(candidates) == 1:
            target_column = candidates[0]
        else:
            raise ValueError(
                "Unable to infer target column; please specify `target_column`. "
                f"Found columns: {df.columns.tolist()}"
            )

    if target_column not in df.columns:
        raise ValueError(f"Column '{target_column}' not found in data")

    y = df[target_column]
    X = df.drop(columns=[target_column])

    # drop rows where feature conversion to numeric fails (e.g. footer rows)
    X = X.apply(pd.to_numeric, errors="coerce")
    valid_mask = X.notna().all(axis=1)
    if not valid_mask.all():
        X = X[valid_mask]
        y = y.loc[valid_mask].reset_index(drop=True)
        # ensure X index aligns with y as well
        X = X.reset_index(drop=True)

    # … additional preprocessing can be added here …
    label_encoder = LabelEncoder().fit(y)
    scaler = StandardScaler().fit(X)
    return scaler.transform(X), label_encoder.transform(y), label_encoder, scaler, X.columns.tolist()