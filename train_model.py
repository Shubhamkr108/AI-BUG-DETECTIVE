import csv
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# Load dataset
X = []
y = []

with open("error_dataset.csv", "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        X.append(row["error_message"])
        y.append(row["error_type"])


# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])


# Train using training data
model.fit(X_train, y_train)


# Evaluate using unseen test data
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== MODEL EVALUATION =====")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))
# Generate confusion matrix
cm = confusion_matrix(y_test, predictions)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(cmap="Blues", xticks_rotation=45)

plt.title("AI Bug Detective - Confusion Matrix")
plt.tight_layout()

# Save confusion matrix
plt.savefig("confusion_matrix.png")

plt.show()

print("Confusion matrix saved successfully!")

# Retrain on the complete dataset for app usage
model.fit(X, y)

# Save the final model
joblib.dump(model, "error_model.pkl")

print("\nModel retrained on full dataset and saved successfully!")