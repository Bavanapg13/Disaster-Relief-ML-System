import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from data_processing import load_and_preprocess

def main():
    os.makedirs("models", exist_ok=True)

    # use the rainfall dataset already present in the repo
    X, y, label_encoder, scaler, feature_names = load_and_preprocess(
        "data/rainfall_by_districts_2019.csv"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nClassification Report:\n")
    # ensure labels and names align with what actually appears in y_test
    unique_labels = sorted(set(y_test))
    if len(unique_labels) == 0:
        print("No test samples available.")
    else:
        names = label_encoder.inverse_transform(unique_labels)
        print(classification_report(y_test, y_pred,
                                    labels=unique_labels,
                                    target_names=names))

    cm = confusion_matrix(y_test, y_pred, labels=unique_labels)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_,
                cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.close()

    joblib.dump({
        "model": model,
        "label_encoder": label_encoder,
        "scaler": scaler
    }, "models/disaster_model.pkl")

    print("Model saved successfully.")

if __name__ == "__main__":
    main()
