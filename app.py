import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Student Result Prediction", layout="centered")

st.title("🎓 Student Result Prediction System")

# -----------------------------
# Generate Dataset
# -----------------------------
np.random.seed(42)
n = 500

study = np.random.randint(1, 13, n)
attendance = np.random.randint(40, 101, n)
marks = np.random.randint(30, 101, n)
assignments = np.random.randint(0, 11, n)
sleep = np.random.randint(4, 11, n)

result = (
    0.3 * study +
    0.2 * attendance +
    0.4 * marks +
    0.1 * assignments
) > 50
result = result.astype(int)

df = pd.DataFrame({
    "Hours_Study": study,
    "Attendance": attendance,
    "Previous_Marks": marks,
    "Assignments_Done": assignments,
    "Sleep_Hours": sleep,
    "Result": result,
})

# -----------------------------
# Train Model
# -----------------------------
X = df.drop("Result", axis=1)
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_sc, y_train)

y_pred = model.predict(X_test_sc)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# -----------------------------
# Tabs
# -----------------------------
tab1, tab2, tab3 = st.tabs(["🎯 Predict", "📊 Data Analysis", "📈 Model Performance"])

with tab1:
    st.subheader("Enter Student Details")
    hours = st.slider("Study Hours", 1, 12, 5)
    attendance_input = st.slider("Attendance (%)", 40, 100, 75)
    prev_marks = st.slider("Previous Marks", 30, 100, 60)
    assignments_input = st.slider("Assignments Done", 0, 10, 5)
    sleep_hours = st.slider("Sleep Hours", 4, 10, 7)

    if st.button("Predict Result"):
        input_data = scaler.transform([[hours, attendance_input, prev_marks, assignments_input, sleep_hours]])
        prediction = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0]

        if prediction == 1:
            st.success("🎉 PASS")
        else:
            st.error("❌ FAIL")

        st.write(f"Confidence (Fail, Pass): {prob}")

with tab2:
    st.subheader("Dataset Overview")
    st.dataframe(df.head())

    st.subheader("Study Hours vs Marks")
    fig1, ax1 = plt.subplots()
    ax1.scatter(df["Hours_Study"], df["Previous_Marks"])
    ax1.set_xlabel("Study Hours")
    ax1.set_ylabel("Marks")
    st.pyplot(fig1)

    st.subheader("Pass vs Fail Distribution")
    fig2, ax2 = plt.subplots()
    df["Result"].value_counts().plot.pie(
        autopct="%1.1f%%",
        labels=["Fail", "Pass"],
        ax=ax2,
    )
    st.pyplot(fig2)

    st.subheader("Marks Distribution")
    fig3, ax3 = plt.subplots()
    ax3.hist(df["Previous_Marks"], bins=10)
    ax3.set_xlabel("Marks")
    ax3.set_ylabel("Frequency")
    st.pyplot(fig3)

with tab3:
    st.subheader("Model Metrics")
    st.metric("Accuracy", f"{accuracy*100:.2f}%")
    st.metric("Precision", f"{precision:.2f}")
    st.metric("Recall", f"{recall:.2f}")
    st.metric("F1 Score", f"{f1:.2f}")

    st.subheader("Confusion Matrix")
    fig4, ax4 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax4)
    ax4.set_xlabel("Predicted")
    ax4.set_ylabel("Actual")
    st.pyplot(fig4)
 
