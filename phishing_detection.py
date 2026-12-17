
# ==========================================================
# PHISHING EMAIL DETECTION MODEL
# Thiranex Internship - Task 3
# Python Machine Learning Project
# ==========================================================

import os
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import hstack

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# 1. LOAD DATASET

DATASET_PATH = "phishing_emails.csv"
TEXT_COLUMN = "email"
LABEL_COLUMN = "label"

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        "Please place phishing_emails.csv in the project folder."
    )

df = pd.read_csv(DATASET_PATH)

print("\nDataset Loaded Successfully!")
print(df.head())


# 2. DATA PREPROCESSING

df = df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN])

df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)

df[LABEL_COLUMN] = (
    df[LABEL_COLUMN].astype(str).str.strip().str.lower()
)

label_mapping = {
    "phishing": 1,
    "spam": 1,
    "malicious": 1,
    "safe": 0,
    "legitimate": 0,
    "ham": 0
}

df["target"] = df[LABEL_COLUMN].map(label_mapping)

df = df.dropna(subset=["target"])
df["target"] = df["target"].astype(int)

if df["target"].nunique() != 2:
    raise ValueError("Dataset must contain both classes.")

print("\nData Preprocessing Completed!")
print(df["target"].value_counts())


# 3. FEATURE EXTRACTION

def extract_features(email):

    email = str(email)

    urls = re.findall(
        r'https?://\S+|www\.\S+',
        email
    )

    url_count = len(urls)

    suspicious_words = [
        "verify", "password", "account",
        "urgent", "login", "bank",
        "suspended", "click", "update", "winner"
    ]

    word_count = sum(
        email.lower().count(word)
        for word in suspicious_words
    )

    special_count = sum(
        not char.isalnum() and not char.isspace()
        for char in email
    )

    email_length = len(email)

    return [
        url_count,
        word_count,
        special_count,
        email_length
    ]


# 4. SPLIT DATASET

X = df[TEXT_COLUMN]
y = df["target"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 5. TF-IDF VECTORIZATION

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)


# 6. NUMERICAL FEATURE EXTRACTION

X_train_features = np.array([
    extract_features(email)
    for email in X_train_text
])

X_test_features = np.array([
    extract_features(email)
    for email in X_test_text
])

scaler = MaxAbsScaler()

X_train_scaled = scaler.fit_transform(X_train_features)
X_test_scaled = scaler.transform(X_test_features)

X_train = hstack([X_train_tfidf, X_train_scaled])
X_test = hstack([X_test_tfidf, X_test_scaled])


# 7. TRAIN MODEL

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("\nModel Training Completed!")


# 8. MODEL EVALUATION

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Safe", "Phishing"],
    zero_division=0
))


# 9. CONFUSION MATRIX

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Safe", "Phishing"],
    yticklabels=["Safe", "Phishing"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Phishing Email Detection")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# 10. EMAIL PREDICTION FUNCTION

def predict_email(email):

    text_features = tfidf.transform([email])

    numerical_features = np.array([
        extract_features(email)
    ])

    scaled_features = scaler.transform(numerical_features)

    final_features = hstack([
        text_features,
        scaled_features
    ])

    prediction = model.predict(final_features)[0]

    probability = model.predict_proba(final_features)[0]

    print("\n------------------------------")
    print("EMAIL DETECTION RESULT")
    print("------------------------------")

    if prediction == 1:
        print("Result: PHISHING EMAIL")
    else:
        print("Result: SAFE EMAIL")

    print(
        "Model Confidence:",
        round(max(probability) * 100, 2),
        "%"
    )


# 11. SAVE MODEL FILES

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/phishing_model.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
joblib.dump(scaler, "models/feature_scaler.pkl")

print("\nModel Files Saved Successfully!")


# 12. TEST EMAILS

print("\nYou can now test your own email messages.")

while True:

    email_input = input(
        "\nEnter email (type exit to stop): "
    )

    if email_input.lower().strip() == "exit":
        print("Program Closed!")
        break

    if not email_input.strip():
        print("Please enter an email.")
        continue

    predict_email(email_input)


print("\nPROJECT COMPLETED SUCCESSFULLY!")
