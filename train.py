# train + compare models: symptom description -> disease (22 classes)
# usage: python train.py
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

train = pd.read_json("data/train.jsonl", lines=True)
test = pd.read_json("data/test.jsonl", lines=True)
X_train, y_train = train["input_text"], train["output_text"]
X_test, y_test = test["input_text"], test["output_text"]
print(f"train {len(train)}, test {len(test)}, {y_train.nunique()} diseases")


def tfidf():
    # word 1-2 grams, drop english stop words
    return TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=1)


models = {
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(C=10, max_iter=2000),
    "Linear SVM": LinearSVC(C=1.0),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
}

# 5 fold CV on train to pick a model, test set only used at the end
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
for name, clf in models.items():
    pipe = Pipeline([("tfidf", tfidf()), ("clf", clf)])
    cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results[name] = {
        "cv_accuracy": round(float(cv_acc.mean()), 4),
        "test_accuracy": round(accuracy_score(y_test, pred), 4),
        "test_macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
    }
    print(f"{name:20s} cv {cv_acc.mean():.3f}  test acc {results[name]['test_accuracy']:.3f}  macro f1 {results[name]['test_macro_f1']:.3f}")

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

# chatbot uses logistic regression: close to the best and gives probabilities (for top 3)
best = Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(C=10, max_iter=2000))])
best.fit(X_train, y_train)
pred = best.predict(X_test)
report = classification_report(y_test, pred, zero_division=0)
print(report)
with open("classification_report.txt", "w") as f:
    f.write(report)

labels = sorted(y_train.unique())
cm = confusion_matrix(y_test, pred, labels=labels)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=False)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Logistic Regression - test set")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)

joblib.dump(best, "model.joblib")
print("saved model.joblib")
