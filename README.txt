COMPLETE OFFLINE APP - YOUR UPLOADED MODEL INCLUDED

QUICK START - WINDOWS 64-BIT
1. ZIP par right-click > Extract All. App ko ZIP ke andar se run na karen.
2. Computer par Python 3.12, 64-bit install hona chahiye. Installer mein pip aur
   Tcl/Tk enable rakhen. Python launcher ya Add Python to PATH bhi enable karen.
   https://www.python.org/downloads/windows/
3. Extracted folder mein setup.bat par double-click karen. Libraries bundled
   wheels se install hongi; is step ko internet ki zaroorat nahin.
4. Setup complete hone par run.bat par double-click karen.
5. Aapka model automatically load hoga. Q1-Q54 ke responses 0-4 mein select
   karen aur Predict dabayen. Coding training file jaisi honi chahiye.

INCLUDED
app.py                    - Desktop app: no web server or Colab required
offline_predict.py        - Prediction engine and optional CSV command line
divorce_model.joblib      - Your exact uploaded model, unchanged
requirements.txt          - Pinned, compatible dependencies
wheels/                   - Windows x64, Python 3.12 dependency installers
setup.bat                 - One-time offline library installation
run.bat                   - Launch the app after setup
check_install.py          - Dependency and model checks
reference.tsv             - Original question descriptions, separator is |
response_template.csv     - Blank Q1-Q54 CSV for entering one response
model_info.json           - Model and validation information

USING THE APP
- All 54 responses are required. Blank and out-of-range values are rejected.
- Load one response from CSV fills the form from a single-row Q1-Q54 file.
- Predict CSV batch processes a CSV with multiple rows and lets you save results.
- Save result writes the current responses and prediction to a local CSV.
- Comma and semicolon CSV separators are supported. Extra columns such as
  record identifiers are preserved in CSV output but are not model inputs.
- 0 = Married / no divorce; 1 = Divorced (recorded dataset classes).
- The model includes its original imputer and scaler; the app applies them.
- No retraining and no network access are performed by the app.

IF THE COMPUTER DOES NOT HAVE PYTHON
Python itself is not included. On an online computer obtain an official Python
3.12 64-bit Windows full installer with pip and Tcl/Tk, transfer it by USB,
install it, and follow the quick-start steps. An embeddable Python ZIP does
not include the desktop GUI components needed here.

COMPATIBILITY
Bundled binary dependencies target Windows x64 and CPython 3.12 only.
The uploaded model records scikit-learn 1.6.1, which is pinned here.
Other original training-library versions were not embedded in the uploaded
file; the included dependency combination was selected and tested locally.
Mac/Linux and other Python versions require their matching dependency wheels.
If setup fails, preserve the error message shown in the setup window.

OPTIONAL COMMAND-LINE USE
Open cmd in this folder, then:
.venv\Scripts\python.exe offline_predict.py --model divorce_model.joblib --csv responses.csv --output predictions.csv

VALIDATION
The actual uploaded model was loaded using scikit-learn 1.6.1 and exercised
with the supplied numeric data, CSV input, feature ordering and invalid inputs.
The model was not trained or modified. Windows binary wheel contents were
checked, but Windows installation and the desktop window were not run here.

SCOPE
This classifies the dataset's recorded married/divorced label. It is not a
validated forecast of a future relationship outcome.

REFERENCES
https://scikit-learn.org/stable/model_persistence.html
https://docs.python.org/3.12/using/windows.html
https://pip.pypa.io/en/stable/user_guide/
Dataset credit: https://doi.org/10.24432/C53W5P
