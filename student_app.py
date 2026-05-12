import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Page Config
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

# Load Dataset
df = pd.read_csv("student_data_100.csv")

# Encode Result
le = LabelEncoder()
df["Final_Result"] = le.fit_transform(df["Final_Result"])

# Features and Target
X = df[[
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Assignments",
    "Internal_Marks"
]]

y = df["Final_Result"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Title
st.title("🎓 Student Performance Prediction System")

st.markdown("### Enter Student Details")

# Input Fields
study_hours = st.slider("📚 Study Hours", 1, 10, 5)

attendance = st.slider("📝 Attendance (%)", 0, 100, 75)

previous_marks = st.slider("📊 Previous Marks", 0, 100, 60)

assignments = st.slider("📂 Assignments Score", 0, 100, 65)

internal_marks = st.slider("🏆 Internal Marks", 0, 100, 70)

# Predict Button
if st.button("Predict Result"):

    new_data = [[
        study_hours,
        attendance,
        previous_marks,
        assignments,
        internal_marks
    ]]

    prediction = model.predict(new_data)

    result = le.inverse_transform(prediction)

    st.success(f"Prediction Result: {result[0]}")

# Show Accuracy
st.info(f"Model Accuracy: {accuracy * 100:.2f}%")

# Dataset Preview
if st.checkbox("Show Dataset"):

    st.write(df.head(10))