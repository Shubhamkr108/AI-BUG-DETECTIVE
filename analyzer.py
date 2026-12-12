import ast
import builtins
import json
import os
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "error_model.pkl"
EXECUTION_TIMEOUT = 3

DEFAULT_EXCLUDE_DIRS: set[str] = {
    ".git",
    "venv",
    ".venv",
    "env",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    "build",
    "dist",
    ".idea",
    ".vscode",
}

SUPPORTED_ERRORS: dict[str, dict[str, str]] = {
    "ZeroDivisionError": {
        "title": "Division by Zero",
        "description": (
            "The program attempted to divide a number by zero. "
            "Python does not allow division by zero."
        ),
        "solution": (
            "Check the denominator before performing the division "
            "and make sure it is not zero."
        ),
        "example": (
            "numerator = 10\n"
            "denominator = 2\n\n"
            "if denominator != 0:\n"
            "    result = numerator / denominator\n"
            "    print(result)"
        ),
    },
    "NameError": {
        "title": "Undefined Name",
        "description": (
            "Python could not find the variable, function, or name "
            "used in your code."
        ),
        "solution": (
            "Check the spelling and make sure the variable or function "
            "is defined before it is used."
        ),
        "example": (
            "name = 'Soumya'\n"
            "print(name)"
        ),
    },
    "TypeError": {
        "title": "Type Mismatch",
        "description": (
            "An operation or function received a value of an incompatible "
            "data type."
        ),
        "solution": (
            "Check the data types involved and convert them when necessary."
        ),
        "example": (
            "age = 20\n"
            "print('Age: ' + str(age))"
        ),
    },
    "ValueError": {
        "title": "Invalid Value",
        "description": (
            "The correct type of value was expected, but the supplied "
            "value was not valid."
        ),
        "solution": (
            "Validate the input or convert it into an acceptable value "
            "before using it."
        ),
        "example": (
            "number = int('25')\n"
            "print(number)"
        ),
    },
    "IndexError": {
        "title": "Index Out of Range",
        "description": (
            "The program tried to access a position in a list or sequence "
            "that does not exist."
        ),
        "solution": (
            "Check the length of the sequence and make sure the index "
            "is within the valid range."
        ),
        "example": (
            "items = ['Python', 'AI', 'ML']\n"
            "print(items[0])"
        ),
    },
    "KeyError": {
        "title": "Missing Dictionary Key",
        "description": (
            "The program tried to access a dictionary key that does not exist."
        ),
        "solution": (
            "Check whether the key exists or use .get() when appropriate."
        ),
        "example": (
            "user = {'name': 'Soumya'}\n"
            "print(user.get('age', 'Not available'))"
        ),
    },
    "SyntaxError": {
        "title": "Invalid Python Syntax",
        "description": (
            "Python could not understand the structure of the submitted code."
        ),
        "solution": (
            "Check brackets, parentheses, indentation, colons, keywords, "
            "operators, and quotation marks."
        ),
        "example": (
            "if age >= 18:\n"
            "    print('Adult')"
        ),
    },
}

_KNOWN_ERROR_TYPES = (
    "ZeroDivisionError",
    "NameError",
    "TypeError",
    "ValueError",
    "IndexError",
    "KeyError",
    "AttributeError",
    "ImportError",
    "ModuleNotFoundError",
    "FileNotFoundError",
    "IndentationError",
    "SyntaxError",
    "UnboundLocalError",
    "OverflowError",
    "RecursionError",
)


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(model_path: str | Path = MODEL_PATH) -> tuple[Any, str]:
    """Load the serialized scikit-learn error classifier without Streamlit."""
    path = Path(model_path)
    if not path.exists() and path == MODEL_PATH:
        prefix_path = Path(sys.prefix) / "error_model.pkl"
        if prefix_path.exists():
            path = prefix_path

    if not path.exists():
        return None, "Model file not found"

    try:
        # Lazy import keeps --syntax-only and non-ML paths fast.
        import joblib

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loaded_model = joblib.load(path)
        return loaded_model, "Loaded successfully"
    except Exception as exc:
        return None, f"Could not load model: {type(exc).__name__}: {exc}"


# ============================================================
# ERROR EXTRACTION & EXPLANATION HELPERS
# ============================================================

_EXCEPTION_LINE_RE = re.compile(
    r"^([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)(?::\s*(.*))?$"
)
_FRAME_HEADER_RE = re.compile(
    r'^\s*File "([^"]+)", line (\d+)(?:, in (.+))?$'
)
_MARKER_LINE_RE = re.compile(r"^\s+[~^]+\s*$")
_REPEAT_LINE_RE = re.compile(r"^\s*\[Previous line repeated (\d+) more times\]\s*$")


def _extract_exception_pair(text: str) -> tuple[str | None, str | None]:
    """Parse (ErrorType, message) from the trailing exception line of a traceback."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return None, None

    for line in reversed(lines):
        if (
            _FRAME_HEADER_RE.match(line)
            or _MARKER_LINE_RE.match("    " + line)
            or _REPEAT_LINE_RE.match(line)
            or line.startswith("Traceback (most recent call last):")
        ):
            continue

        match = _EXCEPTION_LINE_RE.match(line)
        if match:
            exc_name = match.group(1).rsplit(".", 1)[-1]
            exc_msg = (match.group(2) or "").strip()
            return exc_name, exc_msg
        break

    return None, None


def extract_error_type(text: str) -> str:
    """Extract the most likely Python exception name from stderr/traceback."""
    exc_name, _ = _extract_exception_pair(text)
    if exc_name:
        return exc_name

    for error_type in _KNOWN_ERROR_TYPES:
        if error_type in text:
            return error_type

    return "UnknownError"


def extract_error_message(text: str) -> str:
    """Extract the trailing human-readable error message from a traceback."""
    exc_name, exc_msg = _extract_exception_pair(text)
    if exc_name is not None:
        return exc_msg if exc_msg else exc_name

    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return "Unknown error."

    return lines[-1]


def extract_error_line(text: str, filepath: str = "<string>") -> int | None:
    """Extract the line number where an error occurred from a traceback."""
    line_number, _ = _extract_traceback_frame(text, filepath=filepath)
    if line_number is not None:
        return line_number

    line_matches = re.findall(r"line\s+(\d+)", text)
    if line_matches:
        return int(line_matches[-1])

    string_matches = re.findall(r"<string>:(\d+)", text)
    if string_matches:
        return int(string_matches[-1])

    return None


def _paths_match(path_a: str, path_b: str) -> bool:
    """Return True when two file path strings refer to the same source file."""
    if path_a == path_b:
        return True
    if path_a in ("<string>", "<stdin>") or path_b in ("<string>", "<stdin>"):
        return False

    pa = Path(path_a)
    pb = Path(path_b)
    try:
        if pa.resolve() == pb.resolve():
            return True
    except OSError:
        pass
    return pa.name == pb.name


def _extract_traceback_frame(
    traceback_text: str,
    filepath: str = "<string>",
) -> tuple[int | None, str | None]:
    """Extract (line_number, marker_line) for the relevant traceback frame."""
    lines = traceback_text.splitlines()
    frames: list[tuple[str, int, str | None]] = []

    idx = 0
    while idx < len(lines):
        match = _FRAME_HEADER_RE.match(lines[idx])
        if match:
            frame_file = match.group(1)
            frame_line = int(match.group(2))
            marker: str | None = None
            if idx + 2 < len(lines) and _MARKER_LINE_RE.match(lines[idx + 2]):
                marker = lines[idx + 2]
            frames.append((frame_file, frame_line, marker))
        idx += 1

    if not frames:
        return None, None

    if filepath != "<string>":
        for frame_file, frame_line, marker in reversed(frames):
            if _paths_match(frame_file, filepath):
                return frame_line, marker

    _, last_line, last_marker = frames[-1]
    return last_line, last_marker


def build_code_snippet(
    code: str,
    line_number: int | None,
    caret_offset: int | None = None,
    caret_end_offset: int | None = None,
    traceback_marker: str | None = None,
    context: int = 1,
) -> dict[str, Any] | None:
    """Build a small code context window and caret pointer around an error line."""
    if not line_number or not code:
        return None

    lines = code.splitlines()
    if line_number < 1 or line_number > len(lines):
        return None

    start = max(1, line_number - context)
    end = min(len(lines), line_number + context)
    snippet_lines = [
        {
            "line_number": num,
            "text": lines[num - 1],
            "is_error": num == line_number,
        }
        for num in range(start, end + 1)
    ]

    error_text = lines[line_number - 1]
    caret_line: str | None = None

    if caret_offset is not None and caret_offset >= 1:
        col_start = min(caret_offset - 1, len(error_text))
        if caret_end_offset is not None and caret_end_offset > caret_offset:
            col_end = min(caret_end_offset - 1, len(error_text))
            length = max(1, col_end - col_start)
        else:
            length = 1
        prefix = "".join("\t" if ch == "\t" else " " for ch in error_text[:col_start])
        caret_line = prefix + ("^" * length)
    elif traceback_marker:
        raw = (
            traceback_marker[4:]
            if traceback_marker.startswith("    ")
            else traceback_marker
        )
        stripped_indent = error_text[: len(error_text) - len(error_text.lstrip())]
        rel_spaces = len(raw) - len(raw.lstrip())
        markers = raw.strip()
        if markers:
            caret_line = stripped_indent + (" " * rel_spaces) + markers

    return {
        "lines": snippet_lines,
        "error_line": line_number,
        "caret_line": caret_line,
    }


def _read_source_cached(
    frame_file: str,
    fallback_code: str,
    fallback_filepath: str,
    cache: dict[str, str | None],
) -> str | None:
    """Resolve source text for a traceback frame file with caching."""
    if frame_file in cache:
        return cache[frame_file]

    if fallback_code and (
        frame_file == fallback_filepath
        or (fallback_filepath != "<string>" and _paths_match(frame_file, fallback_filepath))
    ):
        cache[frame_file] = fallback_code
        return fallback_code

    if frame_file and not frame_file.startswith("<"):
        path = Path(frame_file)
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                cache[frame_file] = text
                return text
            except OSError:
                pass

    cache[frame_file] = None
    return None


def parse_traceback_frames(
    traceback_text: str,
    code: str = "",
    filepath: str = "<string>",
    context: int = 1,
) -> list[dict[str, Any]]:
    """Parse every frame from a Python traceback in top-to-bottom call order."""
    if not traceback_text:
        return []

    lines = traceback_text.splitlines()
    raw_frames: list[dict[str, Any]] = []
    idx = 0

    while idx < len(lines):
        match = _FRAME_HEADER_RE.match(lines[idx])
        if not match:
            idx += 1
            continue

        frame_file = match.group(1)
        frame_line = int(match.group(2))
        func_name = (match.group(3) or "<module>").strip()
        tb_code_lines: list[str] = []
        marker: str | None = None
        repeat_count: int | None = None

        lookahead = idx + 1
        while lookahead < len(lines):
            candidate = lines[lookahead]
            if _FRAME_HEADER_RE.match(candidate) or candidate.startswith(
                "Traceback (most recent call last):"
            ):
                break
            repeat_match = _REPEAT_LINE_RE.match(candidate)
            if repeat_match:
                repeat_count = int(repeat_match.group(1))
                lookahead += 1
                break
            if _MARKER_LINE_RE.match(candidate):
                marker = candidate
                lookahead += 1
                continue
            if candidate.startswith("    "):
                tb_code_lines.append(candidate[4:])
                lookahead += 1
                continue
            break

        raw_frames.append(
            {
                "file": frame_file,
                "line": frame_line,
                "function": func_name,
                "tb_code": tb_code_lines[0] if tb_code_lines else "",
                "marker": marker,
                "repeat_count": repeat_count,
            }
        )
        idx = lookahead

    if not raw_frames:
        return []

    snippet_context = 0 if len(raw_frames) > 8 else context
    source_cache: dict[str, str | None] = {}
    parsed: list[dict[str, Any]] = []

    for item in raw_frames:
        frame_file = item["file"]
        frame_line = item["line"]
        marker = item["marker"]
        source_text = _read_source_cached(frame_file, code, filepath, source_cache)

        snippet: dict[str, Any] | None = None
        code_line = item["tb_code"].strip()

        if source_text:
            source_lines = source_text.splitlines()
            if 1 <= frame_line <= len(source_lines):
                code_line = source_lines[frame_line - 1].rstrip("\r\n")
            snippet = build_code_snippet(
                code=source_text,
                line_number=frame_line,
                traceback_marker=marker,
                context=snippet_context,
            )

        if snippet is None and item["tb_code"]:
            caret_line: str | None = None
            if marker:
                raw_marker = marker[4:] if marker.startswith("    ") else marker
                if raw_marker.strip():
                    caret_line = raw_marker.rstrip()
            snippet = {
                "lines": [
                    {
                        "line_number": frame_line,
                        "text": item["tb_code"],
                        "is_error": True,
                    }
                ],
                "error_line": frame_line,
                "caret_line": caret_line,
            }

        short_file = (
            frame_file
            if frame_file.startswith("<")
            else Path(frame_file).name
        )
        parsed.append(
            {
                "file": frame_file,
                "short_file": short_file,
                "line": frame_line,
                "function": item["function"],
                "code": code_line.strip(),
                "code_snippet": snippet,
                "repeat_count": item["repeat_count"],
            }
        )

    return parsed


def format_call_path(
    frames: list[dict[str, Any]],
    filepath: str | None = None,
) -> str:
    """Format a top-to-bottom call path such as 'Line 65 -> Line 45 -> Line 29'."""
    if not frames:
        return ""

    same_file = all(
        (filepath and _paths_match(frame["file"], filepath))
        or _paths_match(frame["file"], frames[0]["file"])
        for frame in frames
    )

    parts: list[str] = []
    for frame in frames:
        line_str = f"Line {frame['line']}"
        if same_file or (filepath and _paths_match(frame["file"], filepath)):
            parts.append(line_str)
        else:
            parts.append(f"{frame['short_file']}:{line_str}")
        if frame.get("repeat_count"):
            parts.append(f"[+{frame['repeat_count']} repeats]")

    return " -> ".join(parts)


_BLOCK_HEADER_KEYWORDS = (
    "if",
    "elif",
    "else",
    "for",
    "while",
    "def",
    "class",
    "try",
    "except",
    "finally",
    "with",
)

_HEADER_EXAMPLES = {
    "if": "if x > 5:\n    print(x)",
    "elif": "elif x == 5:\n    print(x)",
    "else": "else:\n    print('done')",
    "for": "for item in items:\n    print(item)",
    "while": "while count > 0:\n    count -= 1",
    "def": "def greet(name):\n    print(name)",
    "class": "class Item:\n    pass",
    "try": "try:\n    run()\nexcept Exception:\n    pass",
    "except": "except ValueError as exc:\n    print(exc)",
    "finally": "finally:\n    cleanup()",
    "with": "with open('data.txt') as f:\n    content = f.read()",
}


def _extract_unexpected_token(
    line_text: str,
    offset: int | None,
    end_offset: int | None,
) -> str:
    if not line_text or offset is None or offset < 1:
        return ""
    col = min(offset - 1, len(line_text))
    if end_offset is not None and end_offset > offset:
        token = line_text[col : min(end_offset - 1, len(line_text))].strip()
        if token:
            return token
    match = re.match(r"[A-Za-z_]\w*|\d+|\S+", line_text[col:])
    return match.group(0) if match else ""


def _describe_preceding_construct(prefix: str) -> str:
    trimmed = prefix.rstrip()
    if not trimmed:
        return ""
    last_char = trimmed[-1]
    if last_char == ")":
        # Walk backwards across balanced parentheses to identify a call name.
        depth = 0
        pos = len(trimmed) - 1
        while pos >= 0:
            if trimmed[pos] == ")":
                depth += 1
            elif trimmed[pos] == "(":
                depth -= 1
                if depth == 0:
                    before_paren = trimmed[:pos].rstrip()
                    name_match = re.search(r"([A-Za-z_]\w*)$", before_paren)
                    if name_match:
                        return f"a complete `{name_match.group(1)}(...)` call"
                    break
            pos -= 1
        return "a closing parenthesis `)`"
    if last_char in ('"', "'"):
        return "a string literal"
    if last_char == "]":
        return "a closing bracket `]`"
    if last_char == "}":
        return "a closing brace `}`"
    if last_char.isdigit():
        return "a numeric literal"
    return ""


def diagnose_syntax_error(error: Exception | str, code: str = "") -> dict[str, str]:
    """Return context-aware explanation, fix, and matching example for SyntaxError."""
    msg = getattr(error, "msg", None) or str(error)
    msg_lower = msg.lower()
    lineno = getattr(error, "lineno", None)
    offset = getattr(error, "offset", None)
    end_offset = getattr(error, "end_offset", None)

    lines = code.splitlines() if code else []
    if lineno and 1 <= lineno <= len(lines):
        line_text = lines[lineno - 1]
    else:
        line_text = (getattr(error, "text", None) or "").rstrip("\r\n")

    line_loc = f" on line {lineno}" if lineno else ""

    # 1. IndentationError / TabError
    if isinstance(error, TabError) or "inconsistent use of tabs and spaces" in msg_lower:
        return {
            "explanation": f"Tabs and spaces are mixed in indentation{line_loc}.",
            "solution": "Convert indentation to consistent spaces (4 spaces per level).",
            "example": "",
        }

    if "expected an indented block" in msg_lower:
        return {
            "explanation": (
                f"A block header ending with `:` expects an indented body{line_loc}, "
                "but none was found."
            ),
            "solution": "Indent the block body by 4 spaces (or add `pass` as a placeholder).",
            "example": "if condition:\n    pass",
        }

    if "unexpected indent" in msg_lower:
        return {
            "explanation": (
                f"Line {lineno or '?'} is indented more deeply than expected without an "
                "opening block header (`if`, `def`, `for`, etc.)."
            ),
            "solution": "Remove the extra leading spaces so this line aligns with the current block.",
            "example": "",
        }

    if "unindent" in msg_lower:
        return {
            "explanation": (
                f"The leading indentation{line_loc} does not match any outer block level."
            ),
            "solution": "Align the leading spaces with the enclosing block (typically multiples of 4 spaces).",
            "example": "",
        }

    # 2. '=' used instead of '==' in condition
    cond_match = re.match(r"^\s*(if|elif|while)\b(.*)$", line_text)
    if (
        "maybe you meant '=='" in msg_lower
        or (cond_match and re.search(r"[^=!<>:]=[^=]", cond_match.group(2)))
    ):
        kw = cond_match.group(1) if cond_match else "if"
        return {
            "explanation": (
                f"Assignment `=` was used inside a `{kw}` condition{line_loc} "
                "instead of equality comparison `==`."
            ),
            "solution": "Replace `=` with `==` to compare values (or `:=` for an assignment expression).",
            "example": f"{kw} x == 5:\n    print('match')",
        }

    # 3. Unclosed brackets / parentheses / braces
    if "was never closed" in msg_lower:
        bracket_match = re.search(r"'([(\[{])'", msg)
        bracket = bracket_match.group(1) if bracket_match else "bracket"
        closing = {"(": ")", "[": "]", "{": "}"}.get(bracket, "closing bracket")
        return {
            "explanation": (
                f"An opening `{bracket}`{line_loc} was never closed with a matching `{closing}`."
            ),
            "solution": f"Add the missing `{closing}` at the end of the expression or enclosing line.",
            "example": "",
        }

    # 4. Unterminated string literal
    if "unterminated string" in msg_lower or "while scanning string" in msg_lower:
        return {
            "explanation": f"A string literal{line_loc} was opened with a quote mark and never closed.",
            "solution": "Add the matching closing quote (`\"` or `'`) or use triple quotes for multi-line text.",
            "example": 'text = "hello"',
        }

    # 5. Missing ':' on block header
    stripped_no_comment = line_text.split("#", 1)[0].rstrip()
    header_match = re.match(
        r"^\s*(if|elif|else|for|while|def|class|try|except|finally|with)\b",
        stripped_no_comment,
    )
    if "expected ':'" in msg_lower or (
        header_match and not stripped_no_comment.endswith(":")
    ):
        kw = header_match.group(1) if header_match else "block"
        return {
            "explanation": (
                f"The `{kw}` statement{line_loc} is missing a trailing colon `:`."
            ),
            "solution": f"Add `:` at the end of the `{kw}` line before the indented body.",
            "example": _HEADER_EXAMPLES.get(kw, ""),
        }

    # 6. Trailing token immediately after ')' or literal (e.g. print("hi")sdf)
    unexpected = _extract_unexpected_token(line_text, offset, end_offset)
    if offset and offset >= 1 and line_text:
        col = min(offset - 1, len(line_text))
        prev_desc = _describe_preceding_construct(line_text[:col])
        if prev_desc and unexpected:
            return {
                "explanation": (
                    f"Unexpected text `{unexpected}` immediately after {prev_desc} "
                    "without an operator or newline."
                ),
                "solution": (
                    f"Remove the trailing `{unexpected}`, separate statements onto a new line, "
                    "or combine values with `+` / `,`."
                ),
                "example": "",
            }

    # 7. Invalid decimal/numeric literal (e.g. 123abc or 012)
    if "invalid decimal literal" in msg_lower or "leading zeros" in msg_lower:
        token_hint = f" (`{unexpected}`)" if unexpected else ""
        return {
            "explanation": (
                f"Invalid number format{token_hint}{line_loc}. Variable names cannot start with "
                "a digit, and decimal integers cannot have leading zeros."
            ),
            "solution": "Separate numbers and identifiers with an operator, or remove leading zeros.",
            "example": "",
        }

    # 8. Missing comma
    if "forgot a comma" in msg_lower:
        return {
            "explanation": (
                f"Two expressions{line_loc} appear next to each other without a comma separator."
            ),
            "solution": "Insert a `,` between items in the list, tuple, dictionary, or call arguments.",
            "example": "",
        }

    # 9. Cannot assign to literal/expression
    if "cannot assign to" in msg_lower:
        return {
            "explanation": (
                f"Python cannot assign a value with `=` to a literal or expression{line_loc}."
            ),
            "solution": "Put a variable name on the left of `=`, or use `==` if you meant comparison.",
            "example": "",
        }

    # 10. Specific fallback (no unrelated example)
    near = f" near `{unexpected}`" if unexpected else ""
    return {
        "explanation": f"Python could not parse the statement{near}{line_loc} ({msg}).",
        "solution": (
            "Inspect the highlighted token and check punctuation, operators, "
            "brackets, or missing newlines."
        ),
        "example": "",
    }


def syntax_error_explanation(error: Exception | str, code: str = "") -> str:
    """Return a plain-English explanation for a Python SyntaxError."""
    return diagnose_syntax_error(error, code=code)["explanation"]


def diagnose_runtime_error(
    error_type: str,
    error_message: str,
    code_line: str = "",
) -> dict[str, str]:
    """Return context-aware explanation, solution, and example for runtime errors."""
    base = get_error_info(error_type)

    if error_type == "NameError":
        match = re.search(r"name '([^']+)' is not defined", error_message)
        if match:
            name = match.group(1)
            return {
                "title": base["title"],
                "explanation": (
                    f"Identifier `{name}` is used before it has been defined in this scope."
                ),
                "solution": (
                    f"Define `{name}` before referencing it, import it if it comes from "
                    f"another module, or check `{name}` for typos."
                ),
                "example": f"{name} = ...  # define before use\nprint({name})",
            }

    if error_type == "UnboundLocalError":
        match = re.search(r"local variable '([^']+)'", error_message)
        if match:
            name = match.group(1)
            return {
                "title": "Unbound Local Variable",
                "explanation": (
                    f"Local variable `{name}` is read before being assigned inside the function."
                ),
                "solution": (
                    f"Initialize `{name}` before reading it, or declare `global {name}` / "
                    "`nonlocal` if modifying an outer variable."
                ),
                "example": "",
            }

    if error_type == "ZeroDivisionError":
        denom_hint = ""
        div_match = re.search(r"(?://|/|%)\s*([^\s),]+)", code_line)
        if div_match:
            denom = div_match.group(1)
            denom_hint = f" (`{denom}` evaluated to 0)"
        return {
            "title": base["title"],
            "explanation": f"Division or modulo by zero occurred{denom_hint}.",
            "solution": "Check that the divisor is not 0 before dividing (e.g., `if divisor != 0:`).",
            "example": "if divisor != 0:\n    result = numerator / divisor",
        }

    if error_type == "IndexError":
        idx_hint = ""
        idx_match = re.search(r"([A-Za-z_]\w*)\[([^\]]+)\]", code_line)
        if idx_match:
            seq_name, idx_expr = idx_match.group(1), idx_match.group(2)
            idx_hint = f" when accessing `{seq_name}[{idx_expr}]`"
        return {
            "title": base["title"],
            "explanation": (
                f"Sequence index out of range{idx_hint} ({error_message}): "
                "the requested position exceeds the sequence length."
            ),
            "solution": (
                "Check the sequence length with `len(...)` before indexing "
                "(valid indices are `0` to `len(seq) - 1`), or iterate directly over items."
            ),
            "example": "if 0 <= idx < len(items):\n    value = items[idx]",
        }

    if error_type == "KeyError":
        key = error_message.strip() or "key"
        return {
            "title": base["title"],
            "explanation": f"Dictionary key {key} does not exist in the target dictionary.",
            "solution": f"Check `if {key} in data:` first or use `data.get({key}, default)`.",
            "example": f"value = data.get({key}, None)",
        }

    if error_type == "TypeError":
        op_match = re.search(
            r"unsupported operand type\(s\) for ([^:]+): '([^']+)' and '([^']+)'",
            error_message,
        )
        if op_match:
            op, left_t, right_t = op_match.groups()
            return {
                "title": base["title"],
                "explanation": f"Operator `{op}` cannot combine `{left_t}` and `{right_t}`.",
                "solution": "Convert one operand to a compatible type (e.g., `str(...)`, `int(...)`, or `float(...)`).",
                "example": "",
            }
        call_match = re.search(r"'([^']+)' object is not callable", error_message)
        if call_match:
            obj_t = call_match.group(1)
            return {
                "title": base["title"],
                "explanation": f"Attempted to call a `{obj_t}` value using `(...)` as if it were a function.",
                "solution": "Check if a variable shadowed a function name, or remove the extra parentheses.",
                "example": "",
            }

    if error_type == "ValueError":
        lit_match = re.search(r"invalid literal for int\(\) with base \d+: (.+)", error_message)
        if lit_match:
            bad_val = lit_match.group(1)
            return {
                "title": base["title"],
                "explanation": f"Cannot convert {bad_val} into an integer.",
                "solution": "Validate the string is numeric or wrap `int(...)` in `try ... except ValueError:`.",
                "example": "try:\n    num = int(raw)\nexcept ValueError:\n    num = 0",
            }

    if error_type == "AttributeError":
        attr_match = re.search(r"'([^']+)' object has no attribute '([^']+)'", error_message)
        if attr_match:
            obj_t, attr = attr_match.groups()
            none_note = " A variable or function likely returned `None` unexpectedly." if obj_t == "NoneType" else ""
            return {
                "title": base["title"],
                "explanation": f"`{obj_t}` has no attribute `{attr}`.{none_note}",
                "solution": f"Verify the object is not `None` and has `.{attr}` before accessing it.",
                "example": "",
            }

    if error_type in ("ModuleNotFoundError", "ImportError"):
        mod_match = re.search(r"No module named '([^']+)'", error_message)
        if mod_match:
            mod = mod_match.group(1)
            return {
                "title": error_type,
                "explanation": f"Python could not find module `{mod}` during import.",
                "solution": f"Verify `{mod}` is installed in the active environment and spelled correctly.",
                "example": "",
            }

    if error_type == "FileNotFoundError":
        return {
            "title": error_type,
            "explanation": f"The target file or path does not exist ({error_message}).",
            "solution": "Verify the file path and working directory, or check `Path(file).exists()` first.",
            "example": "",
        }

    return {
        "title": base["title"],
        "explanation": base["description"],
        "solution": base["solution"],
        "example": base.get("example", ""),
    }


def get_error_info(error_type: str) -> dict[str, str]:
    """Look up title, description, solution, and example for an exception type."""
    if error_type in SUPPORTED_ERRORS:
        return SUPPORTED_ERRORS[error_type]

    return {
        "title": error_type,
        "description": (
            "Python reported an error while executing the submitted program."
        ),
        "solution": (
            "Read the traceback carefully and inspect the highlighted "
            "line and surrounding code."
        ),
        "example": "",
    }


# ============================================================
# ML CLASSIFICATION
# ============================================================

def perform_ml_prediction(
    model_object: Any,
    error_message: str,
    traceback_text: str,
) -> dict[str, Any]:
    """Predict error category and confidence using the trained ML pipeline."""
    if model_object is None:
        return {
            "available": False,
            "prediction": None,
            "confidence": None,
            "reason": "ML model is unavailable.",
        }

    best_result: dict[str, Any] | None = None

    for candidate in (error_message, traceback_text):
        if not candidate:
            continue

        try:
            prediction = model_object.predict([candidate])[0]
            confidence = None

            if hasattr(model_object, "predict_proba"):
                probabilities = model_object.predict_proba([candidate])[0]
                confidence = float(max(probabilities)) * 100.0

            result = {
                "available": True,
                "prediction": str(prediction),
                "confidence": confidence,
                "reason": "Prediction generated from error information.",
            }

            if best_result is None or (
                confidence is not None
                and (
                    best_result["confidence"] is None
                    or confidence > best_result["confidence"]
                )
            ):
                best_result = result
        except Exception:
            continue

    if best_result is not None:
        return best_result

    return {
        "available": False,
        "prediction": None,
        "confidence": None,
        "reason": "The existing model could not process the supplied error information.",
    }


# ============================================================
# CORE ANALYSIS & FOLDER SCANNER
# ============================================================

def _elapsed_ms(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000.0, 2)


def analyze_source(
    code: str,
    model: Any = None,
    filepath: str = "<string>",
    working_dir: Path | str | None = None,
    syntax_only: bool = False,
    timeout: float = EXECUTION_TIMEOUT,
) -> dict[str, Any]:
    """Analyze Python source code via AST parsing, isolated execution, and ML."""
    started_at = time.perf_counter()
    is_disk_file = filepath != "<string>"

    if not code.strip():
        if is_disk_file:
            return {
                "file": filepath,
                "kind": "success",
                "error_type": None,
                "title": "Valid Python",
                "line": None,
                "line_number": None,
                "code_snippet": None,
                "message": "",
                "ml_prediction": None,
                "confidence": None,
                "ml": None,
                "explanation": "",
                "solution": "",
                "example": "",
                "stdout": "",
                "stderr": "",
                "traceback": "",
                "code": code,
                "duration_ms": _elapsed_ms(started_at),
            }

        return {
            "file": filepath,
            "kind": "empty",
            "error_type": None,
            "title": "No code provided",
            "line": None,
            "line_number": None,
            "code_snippet": None,
            "message": "",
            "ml_prediction": None,
            "confidence": None,
            "ml": None,
            "explanation": "",
            "solution": "",
            "example": "",
            "stdout": "",
            "stderr": "",
            "traceback": "",
            "code": code,
            "duration_ms": _elapsed_ms(started_at),
        }

    # --------------------------------------------------------
    # STEP 1: Python syntax analysis
    # --------------------------------------------------------
    try:
        ast.parse(code, filename=filepath)
    except SyntaxError as error:
        error_type = type(error).__name__
        info = get_error_info("SyntaxError")
        diag = diagnose_syntax_error(error, code=code)
        line_number = getattr(error, "lineno", None)
        snippet = build_code_snippet(
            code=code,
            line_number=line_number,
            caret_offset=getattr(error, "offset", None),
            caret_end_offset=getattr(error, "end_offset", None),
        )
        return {
            "file": filepath,
            "kind": "syntax",
            "error_type": error_type,
            "title": info["title"] if error_type == "SyntaxError" else error_type,
            "line": line_number,
            "line_number": line_number,
            "code_snippet": snippet,
            "message": str(error),
            "ml_prediction": None,
            "confidence": None,
            "ml": None,
            "explanation": diag["explanation"],
            "solution": diag["solution"],
            "example": diag["example"],
            "stdout": "",
            "stderr": "",
            "traceback": "",
            "code": code,
            "duration_ms": _elapsed_ms(started_at),
        }

    if syntax_only:
        return {
            "file": filepath,
            "kind": "success",
            "error_type": None,
            "title": "Syntax OK",
            "line": None,
            "line_number": None,
            "code_snippet": None,
            "message": "",
            "ml_prediction": None,
            "confidence": None,
            "ml": None,
            "explanation": "",
            "solution": "",
            "example": "",
            "stdout": "",
            "stderr": "",
            "traceback": "",
            "code": code,
            "duration_ms": _elapsed_ms(started_at),
        }

    # --------------------------------------------------------
    # STEP 2: Controlled execution
    # --------------------------------------------------------
    if is_disk_file:
        target_file = Path(filepath).resolve()
        cwd = (
            str(Path(working_dir).resolve())
            if working_dir is not None
            else str(target_file.parent)
        )
        cmd = [sys.executable, "-I", str(target_file)]
    else:
        cwd = (
            str(Path(working_dir).resolve())
            if working_dir is not None
            else str(BASE_DIR)
        )
        cmd = [sys.executable, "-I", "-c", code]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            cwd=cwd,
        )
    except subprocess.TimeoutExpired:
        return {
            "file": filepath,
            "kind": "timeout",
            "error_type": "TimeoutError",
            "title": "Execution timed out",
            "line": None,
            "line_number": None,
            "code_snippet": None,
            "message": f"Program did not finish within {timeout} seconds.",
            "ml_prediction": None,
            "confidence": None,
            "ml": None,
            "explanation": (
                "The program exceeded the execution timeout. It may contain an "
                "infinite loop, blocking input/network call, or long-running operation."
            ),
            "solution": (
                "Check loop exit conditions and blocking calls, or increase the "
                "timeout if the script requires more time."
            ),
            "example": "",
            "stdout": "",
            "stderr": "",
            "traceback": "",
            "code": code,
            "duration_ms": _elapsed_ms(started_at),
        }
    except Exception as exc:
        return {
            "file": filepath,
            "kind": "execution_failure",
            "error_type": type(exc).__name__,
            "title": "Execution failure",
            "line": None,
            "line_number": None,
            "code_snippet": None,
            "message": str(exc),
            "ml_prediction": None,
            "confidence": None,
            "ml": None,
            "explanation": "The analyzer could not start the Python subprocess.",
            "solution": "Verify the target path and Python interpreter permissions.",
            "example": "",
            "stdout": "",
            "stderr": "",
            "traceback": "",
            "code": code,
            "duration_ms": _elapsed_ms(started_at),
        }

    # --------------------------------------------------------
    # STEP 3: Successful execution
    # --------------------------------------------------------
    if result.returncode == 0:
        return {
            "file": filepath,
            "kind": "success",
            "error_type": None,
            "title": "Code executed successfully",
            "line": None,
            "line_number": None,
            "code_snippet": None,
            "message": "",
            "ml_prediction": None,
            "confidence": None,
            "ml": None,
            "explanation": "",
            "solution": "",
            "example": "",
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "traceback": "",
            "code": code,
            "duration_ms": _elapsed_ms(started_at),
        }

    # --------------------------------------------------------
    # STEP 4: Runtime error extraction & ML classification
    # --------------------------------------------------------
    error_output = result.stderr.strip()
    error_type = extract_error_type(error_output)
    error_message = extract_error_message(error_output)
    line_number, tb_marker = _extract_traceback_frame(error_output, filepath=filepath)
    if line_number is None:
        line_number = extract_error_line(error_output, filepath=filepath)

    source_lines = code.splitlines()
    code_line = (
        source_lines[line_number - 1]
        if line_number and 1 <= line_number <= len(source_lines)
        else ""
    )
    diag = diagnose_runtime_error(error_type, error_message, code_line=code_line)
    snippet = build_code_snippet(
        code=code,
        line_number=line_number,
        traceback_marker=tb_marker,
    )
    ml_result = perform_ml_prediction(model, error_message, error_output)

    return {
        "file": filepath,
        "kind": "runtime",
        "error_type": error_type,
        "title": diag["title"],
        "line": line_number,
        "line_number": line_number,
        "code_snippet": snippet,
        "message": error_message,
        "ml_prediction": ml_result["prediction"],
        "confidence": ml_result["confidence"],
        "ml": ml_result,
        "explanation": diag["explanation"],
        "solution": diag["solution"],
        "example": diag["example"],
        "stdout": result.stdout.strip(),
        "stderr": error_output,
        "traceback": error_output,
        "code": code,
        "duration_ms": _elapsed_ms(started_at),
    }


def _collect_python_files(target: Path, excluded: set[str]) -> list[Path]:
    """Recursively collect .py files under target while pruning excluded folders."""
    if target.is_file():
        return [target]

    collected: list[Path] = []
    for root, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(d for d in dirnames if d not in excluded)
        for filename in sorted(filenames):
            if filename.endswith(".py"):
                collected.append(Path(root) / filename)

    return collected


def scan_path(
    target_path: str | Path,
    model: Any = None,
    syntax_only: bool = False,
    exclude_dirs: set[str] | None = None,
    timeout: float = EXECUTION_TIMEOUT,
) -> list[dict[str, Any]]:
    """Scan a single Python file or recursively scan a directory of .py files."""
    target = Path(target_path)
    if not target.exists():
        raise FileNotFoundError(f"Target path does not exist: {target_path}")

    excluded = (
        DEFAULT_EXCLUDE_DIRS
        if exclude_dirs is None
        else (DEFAULT_EXCLUDE_DIRS | set(exclude_dirs))
    )
    files = _collect_python_files(target, excluded)
    project_root = target.parent if target.is_file() else target

    results: list[dict[str, Any]] = []
    for file_path in files:
        started_at = time.perf_counter()
        try:
            code = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            results.append(
                {
                    "file": str(file_path),
                    "kind": "execution_failure",
                    "error_type": type(exc).__name__,
                    "title": "File read error",
                    "line": None,
                    "line_number": None,
                    "code_snippet": None,
                    "message": str(exc),
                    "ml_prediction": None,
                    "confidence": None,
                    "ml": None,
                    "explanation": "Could not read the Python file from disk.",
                    "solution": "Verify file permissions and path validity.",
                    "example": "",
                    "stdout": "",
                    "stderr": "",
                    "traceback": "",
                    "code": "",
                    "duration_ms": _elapsed_ms(started_at),
                }
            )
            continue

        analysis = analyze_source(
            code=code,
            model=model,
            filepath=str(file_path),
            working_dir=file_path.parent if target.is_file() else project_root,
            syntax_only=syntax_only,
            timeout=timeout,
        )
        results.append(analysis)

    return results
