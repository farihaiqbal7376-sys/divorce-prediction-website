# Streamlit web app

The original `app.py` opened a Tkinter desktop window. Streamlit Community Cloud
runs a browser app on a Linux server, so the web entry point now uses Streamlit
forms, a CSV uploader, and CSV downloads.

## Deploy on Streamlit Community Cloud

1. Keep `app.py`, `requirements.txt`, `offline_predict.py`, and
   `divorce_model.joblib` in the repository root. `reference.tsv` optionally
   adds question descriptions.
2. Use Python 3.12, the `main` branch, and `app.py` as the entry point.
3. Commit the replacement `app.py` and `requirements.txt`. Community Cloud
   detects dependency changes and rebuilds the app. If the previous error is
   still shown after the build, use **Manage app > Reboot app**.

The saved model requires `scikit-learn==1.6.1`; the requirements preserve that
version and the numerical dependencies used to validate this uploaded model.
The web app reuses `offline_predict.py` for validation and preprocessing.

## Run locally

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

All 54 answers must be supplied in the training data's numeric coding. The CSV
uploader supports comma or semicolon separators and preserves extra identifier
columns. The app loads only its bundled model, not uploaded model files.

This package does not retrain or modify the trained model. It classifies the
recorded dataset label, not a validated future relationship outcome.

Official deployment guidance:
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
