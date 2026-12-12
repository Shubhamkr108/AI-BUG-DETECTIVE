🐞 AI Bug Detective

ML-Assisted Python Debugging and Learning Platform

AI Bug Detective is a Python-based debugging application designed to help users identify, understand, and troubleshoot Python programming errors.

It combines Python code execution, error analysis, and Machine Learning-based error classification to provide understandable explanations and suggested corrections.

---

🚀 Quick Start (For Users)

### Option 1: Terminal CLI (`bugscan` — Scan Any Project Folder)

**Case A: Without venv (Global One-Time Install — Recommended)**

Run once in any normal terminal (with no virtual environment active):

```bash
pip install git+https://github.com/Shubhamkr108/AI-BUG-DETECTIVE.git
```

Once installed globally, you can open any Python project folder on your system and run `bugscan` directly without activating any environment.

**Case B: Inside a Virtual Environment (`venv`)**

Activate your virtual environment first (`.\venv\Scripts\Activate.ps1` on Windows PowerShell or `source venv/bin/activate` on macOS/Linux), then run:

```bash
pip install git+https://github.com/Shubhamkr108/AI-BUG-DETECTIVE.git
```

`bugscan` will be available whenever that `venv` is active.

**CLI Commands (Works in Both Cases):**

- `bugscan` — Scan all `.py` files in the current folder
- `bugscan app.py` — Scan a single file
- `bugscan --errors-only` — Show only files with bugs
- `bugscan --syntax-only` — Instant AST syntax check without running code

### Option 2: Web UI (Streamlit — Visual Code Editor)

```bash
git clone https://github.com/Shubhamkr108/AI-BUG-DETECTIVE.git
cd AI-BUG-DETECTIVE
pip install -r requirements.txt
streamlit run app.py
```

---

🚀 Project Overview

Debugging is an essential part of programming, but beginners often struggle to understand error messages and identify the cause of problems in their code.

AI Bug Detective aims to simplify this process by analyzing submitted Python code, detecting errors, explaining what went wrong, and providing possible solutions.

The project also integrates a Machine Learning classifier to predict error categories from error messages.

✨ Features

- Python Code Execution: Execute submitted Python code.
- Syntax Error Detection: Identify Python syntax problems.
- Runtime Error Detection: Detect errors occurring during execution.
- Error Explanation: Explain detected errors in understandable language.
- Suggested Fixes: Provide possible corrections and example code.
- ML-Based Classification: Predict error categories using a trained Machine Learning model.
- Confidence Scores: Display the classifier's prediction confidence.
- Dark Interface: Provide a developer-oriented user interface.

🧠 Supported Error Categories

The current ML classifier supports six error categories:

1. ZeroDivisionError
2. NameError
3. TypeError
4. IndexError
5. KeyError
6. ValueError

🛠️ Technology Stack

Technology| Purpose
Python| Core programming language
Streamlit| Web application interface
Scikit-learn| Machine Learning
TF-IDF| Error message text representation
Logistic Regression| Error classification
AST| Python syntax analysis
Subprocess| Code execution
Joblib| Model serialization

⚙️ How It Works

1. The user enters Python code into the application.
2. The application analyzes the submitted code.
3. Python execution identifies syntax or runtime errors.
4. Error information is processed by the debugging engine.
5. The trained ML classifier predicts an error category.
6. The application displays the explanation, suggested fix, and prediction confidence.

📂 Project Structure

AI-Bug-Detective/
│
├── analyzer.py
├── app.py
├── pyproject.toml
├── scan.py
├── train_model.py
├── test_model.py
├── error_dataset.csv
├── error_model.pkl
├── confusion_matrix.png
├── requirements.txt
└── README.md

💻 Installation and Setup

1. Clone the repository

git clone https://github.com/Shubhamkr108/AI-BUG-DETECTIVE.git

2. Open the project folder

cd AI-BUG-DETECTIVE

3. Create a virtual environment

python -m venv venv

4. Activate the environment

Windows PowerShell:

.\venv\Scripts\Activate.ps1

5. Install dependencies

pip install -r requirements.txt

6. Run the application

streamlit run app.py

The application will open in your browser.

---

🖥️ CLI Usage (bugscan / scan.py)

Install the package inside your virtual environment so `bugscan` is available from any directory:

```powershell
# Editable install (recommended for local development)
pip install -e .

# Or standard install
pip install .
```

Once installed, run `bugscan` from any folder on your system:

```powershell
# Scan the current folder
bugscan .

# Scan a specific file or project and show only failing files
bugscan app.py --errors-only
bugscan ./my_project --errors-only

# Fast, safe AST-only syntax scan (does not execute scripts)
bugscan --syntax-only

# Machine-readable JSON output with custom timeout and ignored directories
bugscan ./my_project --timeout 5 --exclude migrations,scripts --json
```

You can also run the script directly without installing via `python scan.py [target]`. Both `bugscan` and `scan.py` exit with code `0` when all files pass and `1` when syntax, runtime, or timeout issues are found.

📊 Machine Learning Model

The current classifier uses a Scikit-learn Pipeline consisting of:

- TF-IDF Vectorizer
- Logistic Regression Classifier

The model is trained using the error messages contained in the project's dataset.

The project includes a confusion matrix and a separate testing script for model evaluation.

Note: Model confidence scores are classifier outputs and should not be interpreted as guaranteed probabilities of correctness. Evaluation results depend on the dataset and test samples.

🧪 Testing

The application has undergone functional testing covering:

- Six supported error categories.
- Syntax error detection.
- Empty input handling.
- Runtime error handling.
- Error explanations and suggested corrections.
- Execution of corrected example code.

These tests demonstrate the current application's functionality, not guaranteed performance on every Python program.

🔮 Future Enhancements

The project is under active development. Planned improvements include:

- Beginner-friendly Learning Mode.
- Advanced Developer Mode.
- Improved error localization.
- More diverse ML training data and evaluation.
- Context-aware code correction.
- Visual Studio Code integration.
- Jupyter Notebook support.

👩‍💻 Developer

Developed by: Shubham Kumar  
GitHub: [@Shubhamkr108](https://github.com/Shubhamkr108/AI-BUG-DETECTIVE)

AI Bug Detective is an independently developed project currently being expanded with additional debugging and learning capabilities.

---

Project Status

Version 1.0 — Initial Working Release

More improvements and features are planned for future versions.

---

AI Bug Detective — Understand errors. Improve code. Debug smarter.
