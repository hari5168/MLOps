import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib, os, datetime

df = pd.read_csv("iris.csv")

X = df.drop("species", axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

joblib.dump(clf, f"model.joblib")

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
with open("train_log.txt", "w") as f:
    f.write(f"Training completed at {timestamp}\nAccuracy: {clf.score(X_test, y_test)}\n")

