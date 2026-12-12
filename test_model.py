import joblib

# Load the trained model
model = joblib.load("error_model.pkl")

# New error messages not used in our training dataset
test_messages = [
    "attempted to divide a value by zero",
    "variable customer is missing",
    "cannot multiply string with dictionary",
    "the requested list position is invalid",
    "the dictionary does not contain this key",
    "unable to convert text into integer",
    "unknown variable called student",
    "trying to access an element beyond the list size",
    "division operation with zero denominator",
    "incompatible data types in an operation"
]
# Predict error categories
predictions = model.predict(test_messages)

# Display results
print("===== AI BUG DETECTIVE: NEW ERROR TESTS =====\n")

for message, prediction in zip(test_messages, predictions):
    print("Error message:", message)
    print("Predicted category:", prediction)
    print("-" * 50)
    