# Source Review

A local browser interface for the authorship classifier and Bandit checks in Project.ipynb. Users can paste Python, upload a Python file or ZIP, switch review order and download a PDF report with findings and remediation guidance.

## Start the application

From the workspace root, run:

```bash
bash code_review_web/run.sh
```

On a fresh machine, first install the runtime dependencies into a Python 3.12 virtual environment:

```bash
python3.12 -m venv code_review_web/.venv
code_review_web/.venv/bin/python -m pip install -r code_review_web/requirements.txt
```

Open http://127.0.0.1:5050. The server binds to the local machine. Inputs are passed to Bandit for static analysis and temporary files are removed after each review.

## Prepare or rebuild the trained model

A fresh Git checkout excludes locally trained model binaries. If you do not already have a trusted model artifact, install the dependencies listed in the notebook’s installation cell, then run the following command from the project root using that same Python environment:

```bash
python code_review_web/build_model.py /absolute/path/to/Project.ipynb
```

The rebuild trains the three grouped-evaluation baselines and packages the validation-selected model with the notebook's feature extraction and scanning functions. Run this only with a trusted notebook. The application loads its packaged model at startup.

The packaged model was built from 4,000 AIGCodeSet samples. Its held-out accuracy applies to the experiment's unseen programming problems. Authorship is an estimate and Bandit findings require review.
