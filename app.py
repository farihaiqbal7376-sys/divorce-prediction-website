"""Streamlit interface for the saved divorce-status classifier."""
import io
from pathlib import Path

import pandas as pd
import streamlit as st

from offline_predict import load_model, read_responses


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Divorce Status Classifier", layout="wide")


@st.cache_resource
def get_classifier():
    return load_model(ROOT / "divorce_model.joblib")


@st.cache_data
def get_question_descriptions():
    reference = ROOT / "reference.tsv"
    if not reference.exists():
        return {}
    table = pd.read_csv(reference, sep="|", encoding="utf-8-sig")
    return {f"Q{int(row['atribute_id'])}": str(row["description"])
            for _, row in table.iterrows()}


st.title("Divorce Status Classifier")
st.caption("Enter questionnaire responses using the same 0–4 coding as the training data.")
try:
    classifier = get_classifier()
except Exception as error:
    st.error("The saved model could not be loaded. Keep divorce_model.joblib and offline_predict.py next to app.py, and install the supplied requirements.txt.")
    st.caption(str(error))
    st.stop()

question_descriptions = get_question_descriptions()
manual_tab, csv_tab = st.tabs(["Enter responses", "Upload CSV"])

with manual_tab:
    with st.form("questionnaire"):
        columns = st.columns(3)
        answers = {}
        for index, feature in enumerate(classifier.features):
            with columns[index % 3]:
                answers[feature] = st.selectbox(
                    feature, options=[0, 1, 2, 3, 4], index=None,
                    placeholder="Select response", key=feature,
                    help=question_descriptions.get(feature),
                )
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        if any(value is None for value in answers.values()):
            st.error("Please complete all 54 responses before predicting.")
        else:
            try:
                result = classifier.predict(pd.DataFrame([answers]))
            except ValueError as error:
                st.error(str(error))
            else:
                row = result.iloc[0]
                st.success(f"Predicted class: {row['predicted_label']} ({int(row['predicted_class'])})")
                st.download_button(
                    "Download result", result.to_csv(index=False).encode("utf-8"),
                    file_name="prediction.csv", mime="text/csv", on_click="ignore",
                )

with csv_tab:
    st.write("Upload a CSV with Q1 through Q54 columns. One or multiple records are supported.")
    template = pd.DataFrame(columns=classifier.features).to_csv(index=False)
    st.download_button("Download blank CSV template", template.encode("utf-8"),
                       file_name="response_template.csv", mime="text/csv", on_click="ignore")
    uploaded = st.file_uploader("Choose response CSV", type=["csv"])
    if uploaded is not None:
        try:
            records = read_responses(io.BytesIO(uploaded.getvalue()))
            result = classifier.predict(records)
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Please check the CSV: {error}")
        else:
            st.success(f"Predictions completed for {len(result)} records.")
            st.dataframe(result, hide_index=True)
            st.download_button(
                "Download predictions", result.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv", mime="text/csv", on_click="ignore",
            )

st.caption("Outputs are the dataset's married/divorced classes. This is not a validated forecast of future divorce.")
