import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

# 🔹 Load datasets
df1 = pd.read_csv("file1.csv")
df2 = pd.read_csv("file2.csv")
df3 = pd.read_csv("file3.csv")

# 🔹 Standardize columns
def standardize(df):
    df.columns = [col.lower().strip() for col in df.columns]

    mapping = {}

    for col in df.columns:
        if "screen" in col or "usage" in col or "time" in col:
            mapping[col] = "ScreenTime"
        elif "social" in col:
            mapping[col] = "SocialMedia"
        elif "sleep" in col:
            mapping[col] = "Sleep"
        elif "notif" in col:
            mapping[col] = "Notifications"
        elif "addict" in col or "level" in col:
            mapping[col] = "Addicted"

    df = df.rename(columns=mapping)
    df = df.loc[:, ~df.columns.duplicated()]

    required = ["ScreenTime", "SocialMedia", "Sleep", "Notifications", "Addicted"]
    df = df[[col for col in required if col in df.columns]]

    return df

# 🔹 Clean datasets
df1 = standardize(df1)
df2 = standardize(df2)
df3 = standardize(df3)

# 🔹 Combine
df = pd.concat([df1, df2, df3], ignore_index=True)
df = df.dropna()

# 🔹 Convert label to 0/1
def convert_label(x):
    try:
        return 1 if float(x) >= 1 else 0
    except:
        return 0

df["Addicted"] = df["Addicted"].apply(convert_label)

# 🔹 Balance dataset (IMPORTANT FIX)
min_count = df["Addicted"].value_counts().min()
df_balanced = df.groupby("Addicted").apply(lambda x: x.sample(min_count)).reset_index(drop=True)

# 🔹 Features & target
X = df_balanced.drop("Addicted", axis=1)
y = df_balanced["Addicted"]

# 🔹 Scale features (VERY IMPORTANT)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 🔹 Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_scaled, y)

# 🔹 Save both model and scaler
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Model FIXED & trained properly 🚀")
print(df_balanced["Addicted"].value_counts())4