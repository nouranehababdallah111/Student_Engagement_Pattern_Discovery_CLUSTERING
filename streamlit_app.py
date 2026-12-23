import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load saved model package
package = joblib.load("student_clustering_model.pkl")

model = package["model"]
scaler = package["scaler"]
median = package["median"]
features = package["features"]
big = package["big"]

st.title("Student Engagement Clustering")

st.write(
    "Analyze student engagement and identify "
    "the corresponding student group."
)

st.subheader("Enter Student Information")

with st.form("student_form"):
    active_days = st.number_input("Active Days", min_value=0.0, value=30.0)
    avg_clicks_per_day = st.number_input("Average Clicks Per Day", min_value=0.0, value=10.0)
    active_materials = st.number_input("Active Materials", min_value=0.0, value=20.0)
    early_engagement_ratio = st.number_input(
        "Early Engagement Ratio", min_value=0.0, max_value=1.0, value=0.2
    )
    first_access_day = st.number_input("First Access Day", value=0.0)
    submitted_count = st.number_input("Submitted Assessments", min_value=0.0, value=5.0)
    avg_submission_delay = st.number_input("Average Submission Delay", value=0.0)

    submitted = st.form_submit_button("Predict Cluster")

if submitted:
    input_data = pd.DataFrame([{
        "active_days": active_days,
        "avg_clicks_per_day": avg_clicks_per_day,
        "active_materials": active_materials,
        "early_engagement_ratio": early_engagement_ratio,
        "first_access_day": first_access_day,
        "submitted_count": submitted_count,
        "avg_submission_delay": avg_submission_delay
    }])

    if (
        active_days < 0
        or avg_clicks_per_day < 0
        or active_materials < 0
        or submitted_count < 0
    ):
        st.error("Invalid input values.")
    else:
        # Match training preprocessing: if no submissions, set delay to NaN
        if submitted_count == 0:
            input_data["avg_submission_delay"] = np.nan

        # Apply the same log transformation
        input_data[big] = np.log1p(input_data[big])

        # Handle missing values using training median
        input_data = input_data.fillna(median)

        # Apply saved scaler
        scaled_data = scaler.transform(input_data[features])

        # Predict cluster
        prediction = model.predict(scaled_data)[0]

        st.success(f"Predicted Cluster: {prediction}")

        cluster_names = {
            0: "Highly Engaged Students",
            1: "Moderately Engaged Students",
            2: "Low Overall Engagement"
        }

        st.write("Student Group:", cluster_names[prediction])

        # Distance is not a probability
        distances = model.transform(scaled_data)[0]

        st.write(
            "Distance to Assigned Cluster Center:",
            round(distances[prediction], 4)
        )

        st.info(
            "The distance indicates proximity to the cluster "
            "center, not a prediction probability."
        )
