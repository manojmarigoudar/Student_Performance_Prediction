import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("student_data_100.csv")

print("First 5 Rows:")
print(df.head())

# Convert Pass/Fail into numbers
le = LabelEncoder()
df["Final_Result"] = le.fit_transform(df["Final_Result"])

# Input features
X = df[[
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Assignments",
    "Internal_Marks"
]]

# Output target
y = df["Final_Result"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = RandomForestClassifier()

# Train model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

# Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=1))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0,1])

print("\nConfusion Matrix:")
print(cm)


# New Student Prediction
new_student = pd.DataFrame(
    [[5, 85, 75, 80, 78]],
    columns=[
        "Study_Hours",
        "Attendance",
        "Previous_Marks",
        "Assignments",
        "Internal_Marks"
    ]
)

prediction = model.predict(new_student)

result = le.inverse_transform(prediction)

print("\nPrediction for New Student:", result[0])