import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_preprocess(file_path):
    df = pd.read_csv(file_path)

    # Remove "Average" row if present
    df = df[df["S.No"] != "Average"]

    # Convert numeric columns properly
    df["Total Actual Rainfall (June'17 to May'18) in mm"] = pd.to_numeric(
        df["Total Actual Rainfall (June'17 to May'18) in mm"], errors="coerce"
    )
    df["Total Normal Rainfall (June'17 to May'18) in mm"] = pd.to_numeric(
        df["Total Normal Rainfall (June'17 to May'18) in mm"], errors="coerce"
    )

    df = df.dropna()

    # Calculate deviation percentage
    df["Rainfall_Deviation"] = (
        (df["Total Actual Rainfall (June'17 to May'18) in mm"]
         - df["Total Normal Rainfall (June'17 to May'18) in mm"])
        / df["Total Normal Rainfall (June'17 to May'18) in mm"]
    ) * 100

    # Create Severity
    def classify(deviation):
        if deviation > 20:
            return "High"
        elif deviation < -20:
            return "Low"
        else:
            return "Medium"

    df["Severity"] = df["Rainfall_Deviation"].apply(classify)

    # Features for ML
    X = df[[
        "Total Actual Rainfall (June'17 to May'18) in mm",
        "Total Normal Rainfall (June'17 to May'18) in mm",
        "Rainfall_Deviation"
    ]]

    y = df["Severity"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    feature_names = X.columns.tolist()

    return X_scaled, y_encoded, label_encoder, scaler, feature_names
