import ast, json, math, os, re
from collections import Counter
from typing import Dict, List, Optional
import numpy as np
import pycodestyle
import radon.complexity as radon_cc
import radon.raw as radon_raw
import tokenize


def is_valid_python(code: str, min_lines: int = 5, max_lines: int = 200) -> bool:
    if not isinstance(code, str):
        return False
    lines = [line for line in code.strip().split('\n') if line.strip()]
    if not (min_lines <= len(lines) <= max_lines):
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False

DATASET_ID = "basakdemirok/AIGCodeSet"

DATASET_REVISION = "b4d4e69fdbcba2608c99808c6afbf53a3bfd108c"

METADATA = ["label", "source", "problem_id", "submission_id", "generator", "code_hash"]

def get_ast_features(code: str) -> Dict:
    """Extract AST-based syntactic features."""
    feats = {
        'ast_num_functions':        0,
        'ast_num_classes':          0,
        'ast_num_imports':          0,
        'ast_num_decorators':       0,
        'ast_num_comprehensions':   0,
        'ast_num_lambda':           0,
        'ast_num_try_except':       0,
        'ast_num_assert':           0,
        'ast_num_yield':            0,
        'ast_num_return':           0,
        'ast_num_assignments':      0,
        'ast_num_augmented_assign': 0,
        'ast_num_type_annotations': 0,
        'ast_max_nesting_depth':    0,
        'ast_avg_args_per_func':    0.0,
        'ast_num_default_args':     0,
        'ast_num_starred_args':     0,
        'ast_num_fstring':          0,
        'ast_num_walrus':           0,
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return feats

    func_arg_counts = []

    for node in ast.walk(tree):
        t = type(node)
        if t == ast.FunctionDef or t == ast.AsyncFunctionDef:
            feats['ast_num_functions'] += 1
            args = node.args
            total_args = len(args.args) + len(args.posonlyargs) + len(args.kwonlyargs)
            func_arg_counts.append(total_args)
            feats['ast_num_default_args'] += len(args.defaults)
            if args.vararg:  feats['ast_num_starred_args'] += 1
            if args.kwarg:   feats['ast_num_starred_args'] += 1
            feats['ast_num_decorators'] += len(node.decorator_list)
            for arg in args.args:
                if arg.annotation: feats['ast_num_type_annotations'] += 1
            if node.returns: feats['ast_num_type_annotations'] += 1

        elif t == ast.ClassDef:           feats['ast_num_classes'] += 1
        elif t in (ast.Import, ast.ImportFrom): feats['ast_num_imports'] += 1
        elif t in (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp):
            feats['ast_num_comprehensions'] += 1
        elif t == ast.Lambda:             feats['ast_num_lambda'] += 1
        elif t == ast.ExceptHandler:      feats['ast_num_try_except'] += 1
        elif t == ast.Assert:             feats['ast_num_assert'] += 1
        elif t in (ast.Yield, ast.YieldFrom): feats['ast_num_yield'] += 1
        elif t == ast.Return:             feats['ast_num_return'] += 1
        elif t == ast.Assign:             feats['ast_num_assignments'] += 1
        elif t == ast.AugAssign:          feats['ast_num_augmented_assign'] += 1
        elif t == ast.NamedExpr:          feats['ast_num_walrus'] += 1
        elif t == ast.JoinedStr:          feats['ast_num_fstring'] += 1

    feats['ast_avg_args_per_func'] = np.mean(func_arg_counts) if func_arg_counts else 0.0
    feats['ast_max_nesting_depth'] = compute_nesting_depth(tree)
    return feats

def compute_nesting_depth(tree: ast.AST) -> int:
    """Compute maximum nesting depth of control flow structures."""
    CONTROL = (ast.If, ast.For, ast.While, ast.With, ast.Try,
               ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)

    def depth(node, current=0):
        if isinstance(node, CONTROL):
            current += 1
        max_d = current
        for child in ast.iter_child_nodes(node):
            max_d = max(max_d, depth(child, current))
        return max_d

    return depth(tree)

def get_complexity_features(code: str) -> Dict:
    """Cyclomatic complexity and raw metrics via radon."""
    feats = {
        'complexity_avg':        0.0,
        'complexity_max':        0.0,
        'complexity_num_funcs':  0,
        'raw_loc':               0,
        'raw_lloc':              0,
        'raw_sloc':              0,
        'raw_comments':          0,
        'raw_blank':             0,
        'raw_comment_ratio':     0.0,
        'raw_blank_ratio':       0.0,
    }
    try:
        blocks = radon_cc.cc_visit(code)
        if blocks:
            complexities = [b.complexity for b in blocks]
            feats['complexity_avg']       = np.mean(complexities)
            feats['complexity_max']       = max(complexities)
            feats['complexity_num_funcs'] = len(blocks)
    except Exception:
        pass
    try:
        raw = radon_raw.analyze(code)
        feats['raw_loc']      = raw.loc
        feats['raw_lloc']     = raw.lloc
        feats['raw_sloc']     = raw.sloc
        feats['raw_comments'] = raw.comments
        feats['raw_blank']    = raw.blank
        if raw.loc > 0:
            feats['raw_comment_ratio'] = raw.comments / raw.loc
            feats['raw_blank_ratio']   = raw.blank / raw.loc
    except Exception:
        pass
    return feats

AI_TYPICAL_IMPORTS = {
    'typing', 'dataclasses', 'pathlib', 'collections', 'itertools',
    'functools', 'contextlib', 'abc', 'enum', 'logging'
}

AI_TYPICAL_PATTERNS = [
    r'\bOptional\[',
    r'\bList\[',
    r'\bDict\[',
    r'\bTuple\[',
    r'\bUnion\[',
    r'->\s*\w',
    r'\bfrom\s+typing',
    r'@dataclass',
    r'__slots__',
    r'raise\s+ValueError',
    r'raise\s+TypeError',
    r'\bNotImplementedError',
]

def get_semantic_features(code: str) -> Dict:
    feats = {
        'sem_snake_case_ratio':       0.0,
        'sem_camel_case_ratio':       0.0,
        'sem_single_char_vars':       0,
        'sem_descriptive_var_ratio':  0.0,
        'sem_typing_imports':         0,
        'sem_ai_import_count':        0,
        'sem_ai_pattern_count':       0,
        'sem_docstring_present':      0,
        'sem_docstring_length':       0,
        'sem_inline_comments':        0,
        'sem_magic_methods':          0,
        'sem_error_handling_ratio':   0.0,
        'sem_list_comp_vs_loop':      0.0,
        'sem_use_of_enumerate':       0,
        'sem_use_of_zip':             0,
    }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return feats

    names = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)]
    if names:
        snake       = sum(1 for n in names if '_' in n and n.islower())
        camel       = sum(1 for n in names if re.match(r'^[a-z]+[A-Z]', n))
        single      = sum(1 for n in names if len(n) == 1 and n.isalpha())
        descriptive = sum(1 for n in names if len(n) >= 5)
        feats['sem_snake_case_ratio']      = snake / len(names)
        feats['sem_camel_case_ratio']      = camel / len(names)
        feats['sem_single_char_vars']      = single
        feats['sem_descriptive_var_ratio'] = descriptive / len(names)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in AI_TYPICAL_IMPORTS:
                    feats['sem_ai_import_count'] += 1
                if alias.name == 'typing':
                    feats['sem_typing_imports'] += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split('.')[0] in AI_TYPICAL_IMPORTS:
                feats['sem_ai_import_count'] += 1
            if node.module == 'typing':
                feats['sem_typing_imports'] += 1

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            docstr = ast.get_docstring(node)
            if docstr:
                feats['sem_docstring_present'] = 1
                feats['sem_docstring_length']  = max(feats['sem_docstring_length'], len(docstr))

    magic = [n for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
             and n.name.startswith('__') and n.name.endswith('__')]
    feats['sem_magic_methods'] = len(magic)

    feats['sem_ai_pattern_count'] = sum(
        1 for p in AI_TYPICAL_PATTERNS if re.search(p, code)
    )

    feats['sem_inline_comments'] = sum(
        1 for line in code.split('\n')
        if '#' in line and not line.strip().startswith('#')
    )

    feats['sem_use_of_enumerate'] = len(re.findall(r'\benumerate\s*\(', code))
    feats['sem_use_of_zip']       = len(re.findall(r'\bzip\s*\(', code))

    try_count  = len(re.findall(r'\btry\b', code))
    total_ctrl = len(re.findall(r'\b(if|for|while|try|with)\b', code))
    feats['sem_error_handling_ratio'] = try_count / max(total_ctrl, 1)

    lc   = len(re.findall(r'\[.+\bfor\b.+\bin\b', code))
    loop = len(re.findall(r'^\s*for\b', code, re.MULTILINE))
    feats['sem_list_comp_vs_loop'] = lc / max(loop + lc, 1)

    return feats

def get_stylometric_features(code: str) -> Dict:
    feats = {
        'style_avg_line_length':       0.0,
        'style_max_line_length':       0,
        'style_std_line_length':       0.0,
        'style_avg_indent_depth':      0.0,
        'style_spaces_after_comma':    0.0,
        'style_blank_line_ratio':      0.0,
        'style_trailing_whitespace':   0,
        'style_pep8_violations':       0,
        'style_consistent_quotes':     0,
        'style_single_quote_ratio':    0.0,
        'style_double_quote_ratio':    0.0,
        'style_avg_tokens_per_line':   0.0,
        'style_operator_spacing':      0.0,
    }
    lines     = code.split('\n')
    non_empty = [l for l in lines if l.strip()]
    if not non_empty:
        return feats

    lengths = [len(l) for l in non_empty]
    feats['style_avg_line_length'] = np.mean(lengths)
    feats['style_max_line_length'] = max(lengths)
    feats['style_std_line_length'] = np.std(lengths)

    indent_depths = []
    for line in non_empty:
        spaces = len(line) - len(line.lstrip(' '))
        indent_depths.append(spaces // 4)
    feats['style_avg_indent_depth'] = np.mean(indent_depths)

    blank = sum(1 for l in lines if not l.strip())
    feats['style_blank_line_ratio'] = blank / max(len(lines), 1)

    feats['style_trailing_whitespace'] = sum(
        1 for l in lines if l != l.rstrip()
    )

    # PEP 8 violations — simple fallback (avoids pycodestyle escaping issues)
    feats['style_pep8_violations'] = sum(
        1 for l in non_empty if len(l) > 79
    )

    # Quote consistency — fixed, no regex escaping issues
    single_q = code.count("'")
    double_q = code.count('"')
    total_q  = single_q + double_q + 1
    feats['style_single_quote_ratio'] = single_q / total_q
    feats['style_double_quote_ratio'] = double_q / total_q
    feats['style_consistent_quotes']  = 1 if (single_q == 0 or double_q == 0) else 0

    commas = re.findall(r',(.)', code)
    if commas:
        feats['style_spaces_after_comma'] = sum(
            1 for c in commas if c == ' '
        ) / len(commas)

    token_counts = [len(l.split()) for l in non_empty]
    feats['style_avg_tokens_per_line'] = np.mean(token_counts)

    return feats

def extract_all_features(code: str) -> Dict:
    """Extract all three feature categories from a Python code snippet."""
    feats = {}
    feats.update(get_ast_features(code))
    feats.update(get_complexity_features(code))
    feats.update(get_semantic_features(code))
    feats.update(get_stylometric_features(code))
    return feats

from dataclasses import asdict, dataclass, field

from importlib.metadata import PackageNotFoundError, version

from pathlib import Path

import subprocess

import sys

import tempfile

import time

SEVERITY_RANK = {"UNDEFINED": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}

@dataclass
class ScanOutcome:
    status: str
    findings: list = field(default_factory=list)
    errors: list = field(default_factory=list)

@dataclass
class FileReview:
    path: str
    classification: str
    ai_score: Optional[float]
    classification_error: Optional[str]
    scan: ScanOutcome

def run_bandit_scan(path, timeout=30):
    # Bandit parses the file. The target Python program is never imported or run.
    command = [sys.executable, "-m", "bandit", "-f", "json", "-q", str(Path(path).resolve())]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return ScanOutcome("failed", errors=[f"Bandit timed out after {timeout}s"])
    except OSError as error:
        return ScanOutcome("failed", errors=[f"Bandit could not start: {error}"])

    try:
        payload = json.loads(process.stdout)
        raw = payload["results"]
        errors = payload["errors"]
        if not isinstance(raw, list) or not isinstance(errors, list):
            raise ValueError("Unexpected Bandit JSON schema")
        findings = []
        for item in raw:
            findings.append({
                "rule": item["test_id"],
                "description": item.get("issue_text", ""),
                "severity": item.get("issue_severity", "UNDEFINED"),
                "confidence": item.get("issue_confidence", "UNDEFINED"),
                "cwe": (item.get("issue_cwe") or {}).get("id"),
                "line": item.get("line_number"),
            })
        messages = [item.get("reason", "Bandit reported a file error") for item in errors]
    except (ValueError, TypeError, KeyError, AttributeError):
        reason = process.stderr.strip()[-500:] or "Missing or malformed Bandit JSON"
        return ScanOutcome("failed", errors=[reason])

    # Bandit exits with status 1 when findings are present.
    if process.returncode not in (0, 1) or (process.returncode == 1 and not findings and not messages):
        messages.append(f"Unexpected Bandit exit status {process.returncode}")
    if messages:
        return ScanOutcome("partial" if findings else "failed", findings, messages)
    return ScanOutcome("completed", findings)

import tokenize

def review_file(path, relative_path):
    outcome = run_bandit_scan(path)
    try:
        with tokenize.open(path) as file:
            code = file.read()
        prediction = predict_code_origin(code, verbose=False)
        classification = prediction.get("label", "Unknown")
        score = prediction.get("ai_prob")
        classifier_error = prediction.get("error")
    except Exception as error:
        classification, score = "Unknown", None
        classifier_error = f"{type(error).__name__}: {error}"
    return FileReview(relative_path, classification, score, classifier_error, outcome)

def review_order(files, use_ai=False):
    # Unknown authorship scores get a neutral value. Severity is always the primary sort.
    def sort_key(review):
        findings = review.scan.findings
        severity = max((SEVERITY_RANK.get(item["severity"], 0) for item in findings), default=0)
        ai_priority = review.ai_score if use_ai and review.ai_score is not None else 0.5
        return (-severity, -ai_priority, -len(findings), review.path)
    return sorted((review for review in files if review.scan.findings), key=sort_key)

def build_report(files, excluded, duration, target):
    counts = Counter(review.scan.status for review in files)
    labels = Counter(review.classification for review in files)
    try:
        bandit_version = version("bandit")
    except PackageNotFoundError:
        bandit_version = None
    return {
        "bandit_version": bandit_version,
        "target": target,
        "files_discovered": len(files) + len(excluded),
        "files_attempted": len(files),
        "files_excluded": len(excluded),
        "scan_status_counts": dict(counts),
        "classification_counts": dict(labels),
        "files_without_findings": sum(
            review.scan.status == "completed" and not review.scan.findings for review in files
        ),
        "bandit_findings": sum(len(review.scan.findings) for review in files),
        "runtime_seconds": round(duration, 2),
        "review_queue_severity": [review.path for review in review_order(files)],
        "review_queue_ai_assisted": [review.path for review in review_order(files, use_ai=True)],
        "excluded": excluded,
        "files": [asdict(review) for review in files],
    }

EXCLUDED_DIRS = {".git", ".venv", "venv", "env", "__pycache__", "site-packages",
                 "node_modules", "vendor", "build", "dist", ".tox", ".mypy_cache"}

MAX_PYTHON_BYTES = 1_000_000

MAX_IN_SCOPE_FILES = 500

def scan_directory(root, extra_excluded=(), target=None):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Select a directory containing Python source.")
    started = time.perf_counter()
    planned = []
    excluded = list(extra_excluded)
    for parent, directories, filenames in os.walk(root, followlinks=False):
        directories.sort()
        for name in sorted(filenames):
            path = Path(parent) / name
            if path.suffix.lower() != ".py":
                continue
            relative_path = path.relative_to(root)
            if any(part.lower() in EXCLUDED_DIRS for part in relative_path.parts[:-1]):
                excluded.append({"path": relative_path.as_posix(), "reason": "dependency or build directory"})
            elif path.is_symlink() or not path.is_file():
                excluded.append({"path": relative_path.as_posix(), "reason": "not a regular source file"})
            elif path.stat().st_size > MAX_PYTHON_BYTES:
                excluded.append({"path": relative_path.as_posix(), "reason": "file exceeds size limit"})
            else:
                planned.append((path, relative_path.as_posix()))
    if len(planned) > MAX_IN_SCOPE_FILES:
        raise ValueError(f"{len(planned)} source files selected; narrow the scope to {MAX_IN_SCOPE_FILES} or fewer.")
    reviewed = [review_file(path, relative) for path, relative in planned]
    return build_report(reviewed, excluded, time.perf_counter() - started, target or root.name)

from pathlib import PurePosixPath

import shutil

import stat

import zipfile

MAX_ZIP_ENTRIES = 20_000

MAX_ZIP_SOURCE_BYTES = 30_000_000

def scan_zip(archive_path):
    archive_path = Path(archive_path)
    with zipfile.ZipFile(archive_path) as archive, tempfile.TemporaryDirectory() as folder:
        entries = archive.infolist()
        if len(entries) > MAX_ZIP_ENTRIES:
            raise ValueError("ZIP contains too many entries. Select a smaller source archive.")
        source_bytes = 0
        files = []
        excluded = []
        seen = set()
        for entry in entries:
            name = entry.filename
            relative = PurePosixPath(name)
            if (not relative.parts or relative.is_absolute() or ".." in relative.parts
                    or "\\" in name or any(":" in part for part in relative.parts)):
                raise ValueError(f"Unsafe ZIP entry path: {name!r}")
            if entry.is_dir() or relative.suffix.lower() != ".py":
                continue
            if relative in seen:
                raise ValueError(f"Duplicate Python path in ZIP: {name!r}")
            seen.add(relative)
            mode = stat.S_IFMT(entry.external_attr >> 16)
            reason = None
            if any(part.lower() in EXCLUDED_DIRS for part in relative.parts[:-1]):
                reason = "dependency or build directory"
            elif mode not in (0, stat.S_IFREG):
                reason = "not a regular source file"
            elif entry.file_size > MAX_PYTHON_BYTES:
                reason = "file exceeds size limit"
            if reason:
                excluded.append({"path": relative.as_posix(), "reason": reason})
                continue
            source_bytes += entry.file_size
            files.append((entry, relative))

        if source_bytes > MAX_ZIP_SOURCE_BYTES or len(files) > MAX_IN_SCOPE_FILES:
            raise ValueError("ZIP contains too much in-scope Python source. Select a smaller archive.")
        for entry, relative in files:
            path = Path(folder).joinpath(*relative.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as incoming, path.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
        return scan_directory(folder, excluded, archive_path.name)
