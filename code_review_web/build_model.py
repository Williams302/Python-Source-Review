"""Prepare the web model from the trusted, local Project.ipynb."""
import argparse
import ast
import json
import os
import pickle
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("notebook", type=Path)
args = parser.parse_args()
notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
root = Path(__file__).resolve().parent
cells = ["".join(cell["source"]) for cell in notebook["cells"]]

# Reuse the notebook's grouped evaluation and validation-selected baseline.
scope = {"__name__": "__main__"}
with tempfile.TemporaryDirectory(prefix="code-review-training-") as work:
    os.chdir(work)
    try:
        for number in (5, 7, 9, 10, 12, 13, 15, 17):
            exec(compile(cells[number - 1], f"notebook cell {number}", "exec"), scope)
    finally:
        os.chdir(root)

runtime_cells = (7, 9, 33, 34, 35, 36, 39, 44)
parts = ["""import ast, json, math, os, re
from collections import Counter
from typing import Dict, List, Optional
import numpy as np
import pycodestyle
import radon.complexity as radon_cc
import radon.raw as radon_raw
import tokenize
"""]
for number in runtime_cells:
    code = cells[number - 1]
    for statement in ast.parse(code).body:
        if isinstance(statement, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
            if getattr(statement, "name", "") == "build_final_dataset":
                continue
            start = min([statement.lineno] + [node.lineno for node in getattr(statement, "decorator_list", [])])
            parts.append("\n".join(code.splitlines()[start - 1:statement.end_lineno]))
        elif isinstance(statement, ast.Assign) and all(
            isinstance(target, ast.Name) and target.id.isupper() for target in statement.targets
        ):
            parts.append(ast.get_source_segment(code, statement))

best = scope["best_result"]
artifact = root / "artifacts"
artifact.mkdir(exist_ok=True)
with (artifact / "model.pkl").open("wb") as file:
    pickle.dump({"pipeline": best["model_object"], "features": scope["feature_cols"],
                 "threshold": best["threshold"], "name": best["model_name"],
                 "accuracy": best["test_accuracy"]}, file)
(artifact / "runtime.py").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
print(f'Prepared {best["model_name"]} with held-out accuracy {best["test_accuracy"]:.2%}')
