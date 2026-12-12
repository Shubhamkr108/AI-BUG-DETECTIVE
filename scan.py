import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from analyzer import (
    EXECUTION_TIMEOUT,
    load_model,
    perform_ml_prediction,
    scan_path,
)


ERROR_KINDS = {"syntax", "runtime", "timeout", "execution_failure"}


class Palette:
    """Minimal ANSI color helper with automatic TTY/NO_COLOR fallback."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def magenta(self, text: str) -> str:
        return self._wrap("35", text)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bugscan",
        description="AI Bug Detective CLI — scan Python files or project folders for syntax and runtime bugs.",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=".",
        help="Path to a .py file or project folder (defaults to current directory).",
    )
    parser.add_argument(
        "--syntax-only",
        action="store_true",
        help="Check Python syntax via AST without executing scripts.",
    )
    parser.add_argument(
        "--errors-only",
        action="store_true",
        help="Hide clean files and print only files with issues.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON for automation or editor integration.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=EXECUTION_TIMEOUT,
        help=f"Execution timeout per file in seconds (default: {EXECUTION_TIMEOUT}).",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="DIR1,DIR2",
        help="Comma-separated folder names to ignore in addition to defaults.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colors in terminal output.",
    )
    return parser.parse_args(argv)


def _parse_excludes(raw_excludes: list[str]) -> set[str] | None:
    extra: set[str] = set()
    for item in raw_excludes:
        for name in item.split(","):
            cleaned = name.strip()
            if cleaned:
                extra.add(cleaned)
    return extra or None


def _enrich_runtime_ml(results: list[dict[str, Any]]) -> None:
    """Load the ML model at most once per CLI run if any runtime error occurred."""
    runtime_results = [r for r in results if r["kind"] == "runtime"]
    if not runtime_results:
        return

    model, _ = load_model()
    if model is None:
        return

    for result in runtime_results:
        ml_result = perform_ml_prediction(
            model,
            result.get("message", ""),
            result.get("traceback", ""),
        )
        result["ml"] = ml_result
        result["ml_prediction"] = ml_result["prediction"]
        result["confidence"] = ml_result["confidence"]


def _format_location(result: dict[str, Any]) -> str:
    file_path = result["file"]
    line = result.get("line")
    return f"{file_path}:{line}" if line else file_path


def _print_code_snippet(snippet: dict[str, Any] | None, color: Palette) -> None:
    if not snippet or not snippet.get("lines"):
        return

    lines = snippet["lines"]
    width = max(len(str(entry["line_number"])) for entry in lines)
    caret_line = snippet.get("caret_line")

    print(f"  {color.cyan('Code:')}")
    for entry in lines:
        num = f"{entry['line_number']:>{width}}"
        text = entry["text"]
        if entry["is_error"]:
            prefix = color.red(f"  > {num} |")
            body = f" {color.bold(text)}" if text else ""
            print(f"{prefix}{body}")
            if caret_line:
                pad = " " * width
                print(f"    {color.dim(pad + ' |')} {color.yellow(caret_line)}")
        else:
            prefix = color.dim(f"    {num} |")
            body = f" {color.dim(text)}" if text else ""
            print(f"{prefix}{body}")


def _print_issue(result: dict[str, Any], color: Palette) -> None:
    location = _format_location(result)
    error_type = result.get("error_type") or result["kind"].upper()

    print(f"{color.red('[FAIL]')} {color.bold(location)}  {color.red(error_type)}")
    _print_code_snippet(result.get("code_snippet"), color)

    if result.get("ml_prediction"):
        confidence = result.get("confidence")
        conf_str = f" ({confidence:.2f}%)" if confidence is not None else ""
        print(
            f"  {color.magenta('ML Category:')} {result['ml_prediction']}{conf_str}"
        )

    if result.get("message"):
        print(f"  {color.yellow('Message:')}     {result['message']}")

    if result.get("explanation"):
        print(f"  {color.cyan('Why:')}         {result['explanation']}")

    if result.get("solution"):
        print(f"  {color.green('How to Fix:')}  {result['solution']}")

    example = result.get("example")
    if example:
        print(f"  {color.dim('Example:')}")
        for line in example.splitlines():
            print(f"    {color.dim(line)}")

    print()


def _to_json_item(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "file": result["file"],
        "kind": result["kind"],
        "error_type": result.get("error_type"),
        "line": result.get("line"),
        "code_snippet": result.get("code_snippet"),
        "message": result.get("message", ""),
        "ml_prediction": result.get("ml_prediction"),
        "confidence": result.get("confidence"),
        "explanation": result.get("explanation", ""),
        "solution": result.get("solution", ""),
        "example": result.get("example", ""),
        "duration_ms": result.get("duration_ms", 0.0),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = Path(args.target)

    if not target.exists():
        if args.json:
            print(json.dumps({"error": f"Path not found: {args.target}"}))
        else:
            print(f"Error: Path not found: {args.target}", file=sys.stderr)
        return 2

    if args.timeout <= 0:
        if args.json:
            print(json.dumps({"error": "--timeout must be greater than 0"}))
        else:
            print("Error: --timeout must be greater than 0", file=sys.stderr)
        return 2

    started_at = time.perf_counter()
    exclude_dirs = _parse_excludes(args.exclude)

    results = scan_path(
        target_path=target,
        model=None,
        syntax_only=args.syntax_only,
        exclude_dirs=exclude_dirs,
        timeout=args.timeout,
    )

    if not args.syntax_only:
        _enrich_runtime_ml(results)

    total_duration = time.perf_counter() - started_at
    error_results = [r for r in results if r["kind"] in ERROR_KINDS]
    total_count = len(results)
    error_count = len(error_results)
    passed_count = total_count - error_count

    if args.json:
        visible = error_results if args.errors_only else results
        payload = {
            "target": str(target),
            "syntax_only": args.syntax_only,
            "summary": {
                "total": total_count,
                "passed": passed_count,
                "errors": error_count,
                "duration_s": round(total_duration, 3),
            },
            "results": [_to_json_item(item) for item in visible],
        }
        print(json.dumps(payload, indent=2))
        return 1 if error_count > 0 else 0

    use_color = (
        not args.no_color
        and sys.stdout.isatty()
        and os.environ.get("NO_COLOR") is None
    )
    color = Palette(enabled=use_color)

    if total_count == 0:
        print(color.yellow(f"No Python (.py) files found under: {target}"))
        print(
            f"Scanned 0 files in {total_duration:.2f}s | Passed: 0 | Errors: 0"
        )
        return 0

    for result in results:
        if result["kind"] in ERROR_KINDS:
            _print_issue(result, color)
        elif not args.errors_only:
            duration = result.get("duration_ms", 0.0)
            print(
                f"{color.green('[OK]')}   {result['file']} "
                f"{color.dim(f'({duration:.0f} ms)')}"
            )

    summary = (
        f"Scanned {total_count} file{'s' if total_count != 1 else ''} "
        f"in {total_duration:.2f}s | Passed: {passed_count} | Errors: {error_count}"
    )
    print("-" * len(summary))
    print(color.bold(summary))

    return 1 if error_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
