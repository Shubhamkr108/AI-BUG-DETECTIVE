import html
import textwrap

import streamlit as st

from analyzer import (
    EXECUTION_TIMEOUT,
    SUPPORTED_ERRORS,
    analyze_source,
    get_error_info,
    load_model as load_ml_model,
)

try:
    from code_editor import code_editor
    CODE_EDITOR_AVAILABLE = True
except ImportError:
    CODE_EDITOR_AVAILABLE = False


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Bug Detective",
    page_icon="🐞",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SAMPLE PROGRAMS
# ============================================================

SAMPLES = {
    "IndexError": """numbers = [10, 20, 30]

print(numbers[5])
""",

    "ZeroDivisionError": """x = 10
y = 0

result = x / y

print(result)
""",

    "NameError": """name = "Soumya"

print(student_name)
""",

    "TypeError": """name = "Soumya"
age = 21

result = name + age

print(result)
""",

    "ValueError": """number = int("hello")

print(number)
""",

    "KeyError": """student = {
    "name": "Soumya"
}

print(student["age"])
""",

    "Valid Python": """def calculate_average(numbers):
    total = sum(numbers)
    return total / len(numbers)


scores = [80, 85, 90]

average = calculate_average(scores)

print("Average:", average)
""",

    "SyntaxError": """def greet(name)
    print("Hello", name)


greet("Soumya")
""",

    "Infinite Loop": """counter = 0

while True:
    counter += 1

print(counter)
""",
}


# ============================================================
# DARK PROFESSIONAL UI
# ============================================================

st.markdown(
    """
<style>

:root {
    --bg: #0b0f14;
    --surface: #111720;
    --surface-2: #151d27;
    --surface-3: #1a2430;
    --border: #263241;

    --text: #eef2f6;
    --text-soft: #c4ccd6;
    --muted: #8b97a5;

    --blue: #5da9ff;
    --green: #45d483;
    --red: #ff6478;
    --yellow: #e9bd55;
    --purple: #ad91f5;
}


/* =========================
   GLOBAL APP
========================= */

html,
body,
.stApp,
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(
            circle at 85% 0%,
            rgba(93, 169, 255, 0.055),
            transparent 32%
        ),
        var(--bg) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stToolbar"],
#MainMenu,
footer {
    visibility: hidden !important;
}


/* =========================
   MAIN CONTENT
========================= */

.block-container {
    max-width: 1500px !important;
    padding-top: 2rem !important;
    padding-bottom: 4rem !important;
}


/* =========================
   SIDEBAR
========================= */

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div,
[data-testid="stSidebarContent"] {
    background: #0d1218 !important;
    background-color: #0d1218 !important;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #202a36 !important;
}


/* =========================
   TEXT
========================= */

h1, h2, h3, h4, h5, h6 {
    color: var(--text) !important;
}

p {
    color: var(--text-soft);
}

label {
    color: var(--text-soft) !important;
}


/* =========================
   BUTTONS
========================= */

.stButton > button {
    background: #18222d !important;
    color: #e9eef4 !important;

    border: 1px solid #303d4c !important;
    border-radius: 7px !important;

    min-height: 42px !important;

    font-weight: 600 !important;

    box-shadow: none !important;
}

.stButton > button:hover {
    background: #202d3b !important;
    border-color: #4b5d70 !important;
    color: #ffffff !important;
}


/* =========================
   INPUTS
========================= */

textarea,
input {
    background: #0d131a !important;
    color: #e5ebf2 !important;

    border: 1px solid #303c4b !important;
    border-radius: 7px !important;
}

textarea:focus,
input:focus {
    border-color: #4e83b7 !important;
    box-shadow: 0 0 0 1px #4e83b7 !important;
}

textarea::placeholder,
input::placeholder {
    color: #647180 !important;
}


/* =========================
   SELECT BOX
========================= */

[data-baseweb="select"] > div {
    background: #121a23 !important;
    color: #e5ebf2 !important;

    border: 1px solid #303c4b !important;
    border-radius: 7px !important;
}

[data-baseweb="select"] span {
    color: #dce4ec !important;
}


/* Dropdown */

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background: #121a23 !important;
    border-color: #303c4b !important;
}

[data-baseweb="menu"] li {
    background: #121a23 !important;
    color: #dce4ec !important;
}

[data-baseweb="menu"] li:hover {
    background: #202c39 !important;
}


/* =========================
   EXPANDERS
========================= */

[data-testid="stExpander"] {
    background: #111720 !important;
    border: 1px solid #263241 !important;
    border-radius: 8px !important;
}

[data-testid="stExpander"] details {
    background: #111720 !important;
}

[data-testid="stExpander"] summary {
    background: #111720 !important;
    color: #dce4ec !important;
}


/* =========================
   ALERTS
========================= */

[data-testid="stAlert"] {
    background: #121a23 !important;
    color: #dce4ec !important;
    border: 1px solid #303c4b !important;
}


/* =========================
   METRICS
========================= */

[data-testid="stMetric"] {
    background: #111720 !important;
    border: 1px solid #263241 !important;
    border-radius: 8px !important;
    padding: 14px !important;
}

[data-testid="stMetricLabel"] {
    color: #8995a3 !important;
}

[data-testid="stMetricValue"] {
    color: #eef2f6 !important;
}


/* =========================
   YOUR CUSTOM PANELS
========================= */

.panel {
    background: #111720 !important;
    border: 1px solid #263241 !important;
    border-radius: 9px !important;

    padding: 17px !important;
    margin-bottom: 14px !important;
}

.panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
}

.panel-title {
    color: #eef2f6 !important;
    font-weight: 600;
    font-size: 0.98rem;
}

.panel-subtitle {
    color: #8995a3 !important;
    font-size: 0.8rem;
    margin-top: 2px;
}

.section-label {
    color: #9da9b6 !important;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    margin-bottom: 8px;
}


/* =========================
   RESULT CARDS
========================= */

.result-card {
    background: #111720 !important;
    border: 1px solid #263241 !important;
    border-radius: 9px !important;

    padding: 18px !important;
    margin-bottom: 14px !important;
}

.result-card.error {
    border-left: 3px solid var(--red) !important;
}

.result-card.success {
    border-left: 3px solid var(--green) !important;
}

.result-card.warning {
    border-left: 3px solid var(--yellow) !important;
}

.result-card.ai {
    border-left: 3px solid var(--purple) !important;
}

.result-title {
    color: #eef2f6 !important;
}

.result-text {
    color: #aeb8c3 !important;
}

.result-text strong {
    color: #e7edf3 !important;
}


/* =========================
   CODE BOX
========================= */

.code-box {
    background: #0b1016 !important;
    border: 1px solid #263241 !important;

    border-radius: 8px !important;
    overflow: hidden !important;

    margin: 8px 0 14px 0 !important;
}

.code-header {
    background: #141c25 !important;
    border-bottom: 1px solid #263241 !important;
    padding: 8px 12px !important;
}

.code-title {
    color: #8793a0 !important;
}

.code-content {
    background: #0b1016 !important;
    color: #d7e0e9 !important;

    padding: 14px !important;

    font-family:
        "JetBrains Mono",
        "Cascadia Code",
        Consolas,
        monospace !important;

    font-size: 0.78rem !important;
    line-height: 1.65 !important;
    white-space: pre-wrap;
    word-break: break-word;
}


/* =========================
   PROBLEM LOCATION
========================= */

.location-box {
    background: #111720 !important;
    border: 1px solid #303b49 !important;

    border-radius: 8px !important;
    overflow: hidden !important;
}

.location-header {
    background: #171f29 !important;
    border-bottom: 1px solid #293542 !important;

    color: #8d99a7 !important;
    padding: 9px 12px !important;
}

.location-line {
    background: #111720 !important;
    color: #aeb8c3 !important;

    border-bottom: 1px solid #1d2731 !important;
    padding: 7px 12px !important;
    font-family:
        "JetBrains Mono",
        "Cascadia Code",
        Consolas,
        monospace !important;
    font-size: 0.8rem !important;
    white-space: pre-wrap;
}

.location-line.problem {
    background: #29161b !important;
    color: #ffb1ba !important;

    border-left: 3px solid var(--red) !important;
}

.line-number {
    color: #697684 !important;
}


/* =========================
   SUGGESTED FIX
========================= */

.suggestion-box {
    background: #121c19 !important;
    border: 1px solid #294338 !important;

    border-radius: 8px !important;
    padding: 15px !important;

    color: #dce9e2 !important;
}


/* =========================
   EXPLANATION
========================= */

.explanation-box {
    background: #151820 !important;
    border: 1px solid #303342 !important;

    border-radius: 8px !important;
    padding: 15px !important;

    color: #d8dee7 !important;
}


/* =========================
   BADGES
========================= */

.badge {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
}

.badge-error {
    color: #ffabb5 !important;
    background: #29161b !important;
    border: 1px solid #5a2933 !important;
}

.badge-success {
    color: #8be3ae !important;
    background: #12251b !important;
    border: 1px solid #295338 !important;
}

.badge-ai {
    color: #d0c2ff !important;
    background: #1b1728 !important;
    border: 1px solid #3d315c !important;
}

.badge-info {
    color: #99ccff !important;
    background: #12202e !important;
    border: 1px solid #2b4d70 !important;
}

.badge-warning {
    color: #f3d27d !important;
    background: #28200f !important;
    border: 1px solid #51401c !important;
}


/* =========================
   SIDEBAR CUSTOM
========================= */

.sidebar-brand {
    color: #eef2f6 !important;
}

.sidebar-muted {
    color: #7e8a98 !important;
}

.sidebar-section {
    color: #82909e !important;
}

.model-status {
    background: #111720 !important;
    border: 1px solid #263241 !important;
    border-radius: 7px !important;
}

.model-status-title {
    color: #d2dbe4 !important;
}

.model-status-text {
    color: #778391 !important;
}


/* =========================
   DIVIDERS
========================= */

hr {
    border-color: #202a35 !important;
}


/* =========================
   SCROLLBAR
========================= */

::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: #0b0f14;
}

::-webkit-scrollbar-thumb {
    background: #303d4b;
    border-radius: 8px;
}

::-webkit-scrollbar-thumb:hover {
    background: #435366;
}


/* =========================
   FOOTER
========================= */

.app-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    padding: 14px 18px;
    margin-bottom: 20px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
}

.brand {
    font-size: 1.55rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1.2;
}

.brand-accent {
    color: var(--blue);
}

.subtitle {
    color: var(--muted);
    font-size: 0.86rem;
    margin-top: 4px;
}

.local-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    background: #12251b;
    border: 1px solid #295338;
    color: #8be3ae;
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
    display: inline-block;
}

.app-footer {
    color: #56616e !important;
    border-top: 1px solid #1d2731 !important;
    text-align: center;
    padding-top: 16px;
    margin-top: 12px;
    font-size: 0.8rem;
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():
    return load_ml_model()

model, model_status = load_model()


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_CODE = """# AI Bug Detective
# Try changing this code and analyze it.

numbers = [10, 20, 30]

result = numbers[5]

print(result)
"""

if "code" not in st.session_state:
    st.session_state.code = DEFAULT_CODE

if "analysis" not in st.session_state:
    st.session_state.analysis = None


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def escape(value):
    return html.escape(str(value))


def render_html(markup):
    st.markdown(textwrap.dedent(markup).strip(), unsafe_allow_html=True)


def render_code(code, title="Source code"):
    render_html(
        f"""
<div class="code-box">
  <div class="code-header">
    <div class="code-title">{escape(title)}</div>
  </div>
  <div class="code-content">{escape(code)}</div>
</div>
"""
    )


def render_badge(text, badge_type="info"):
    return (
        f'<span class="badge badge-{badge_type}">'
        f'{escape(text)}</span>'
    )


def render_card(title, content, card_type="normal"):
    render_html(
        f"""
<div class="result-card {card_type}">
  <div class="result-title">{escape(title)}</div>
  <div class="result-text">{content}</div>
</div>
"""
    )


def render_problem_location(code, line_number):
    if not line_number:
        return

    lines = code.splitlines()

    if line_number < 1 or line_number > len(lines):
        return

    start = max(0, line_number - 3)
    end = min(len(lines), line_number + 2)

    rows = []

    for index in range(start, end):
        current_line = index + 1
        is_problem = current_line == line_number

        css_class = "location-line problem" if is_problem else "location-line"

        rows.append(
            f'<div class="{css_class}">'
            f'<span class="line-number">{current_line:>3}</span> '
            f'{escape(lines[index])}'
            f'</div>'
        )

    render_html(
        f"""
<div class="location-box">
  <div class="location-header">Problem location · line {line_number}</div>
  {''.join(rows)}
</div>
"""
    )


# ============================================================
# ANALYSIS RESULT UI
# ============================================================

def render_analysis(result):
    kind = result["kind"]

    # --------------------------------------------------------
    # EMPTY
    # --------------------------------------------------------

    if kind == "empty":
        render_card(
            "No code provided",
            (
                'Write some Python code in the editor and click '
                '<strong>Analyze Code</strong>.'
            ),
            "warning",
        )
        return

    # --------------------------------------------------------
    # SYNTAX ERROR
    # --------------------------------------------------------

    if kind == "syntax":
        render_card(
            "Syntax error detected",
            (
                f'{render_badge("SYNTAX ERROR", "error")}'
                f'<br><br>'
                f'<strong>Python could not parse your code.</strong>'
                f'<br><br>'
                f'{escape(result["message"])}'
            ),
            "error",
        )

        if result.get("line_number"):
            render_problem_location(
                result["code"],
                result["line_number"],
            )

        info = get_error_info("SyntaxError")
        explanation = result.get("explanation") or info["description"]
        solution = result.get("solution") or info["solution"]
        example = result.get("example") or info["example"]

        render_card(
            "What went wrong",
            escape(explanation),
            "error",
        )

        render_card(
            "Suggested fix",
            escape(solution),
            "normal",
        )

        if example:
            render_code(
                example,
                "Example of valid syntax",
            )

        return

    # --------------------------------------------------------
    # TIMEOUT
    # --------------------------------------------------------

    if kind == "timeout":
        render_card(
            "Execution timed out",
            (
                f'{render_badge("TIMEOUT", "warning")}'
                f'<br><br>'
                f'<strong>Your program did not finish within '
                f'{EXECUTION_TIMEOUT} seconds.</strong>'
                f'<br><br>'
                f'It may contain an infinite loop or another '
                f'long-running operation.'
            ),
            "warning",
        )

        return

    # --------------------------------------------------------
    # EXECUTION FAILURE
    # --------------------------------------------------------

    if kind == "execution_failure":
        render_card(
            "Execution could not be completed",
            escape(result["message"]),
            "error",
        )
        return

    # --------------------------------------------------------
    # SUCCESS
    # --------------------------------------------------------

    if kind == "success":
        render_card(
            "Code executed successfully",
            (
                f'{render_badge("NO ERRORS", "success")}'
                f'<br><br>'
                f'<strong>No syntax or runtime errors were detected.</strong>'
                f'<br><br>'
                f'Your Python program completed successfully.'
            ),
            "success",
        )

        if result["stdout"]:
            render_code(
                result["stdout"],
                "Program output",
            )
        else:
            render_card(
                "Program output",
                "The program completed successfully without producing output.",
                "normal",
            )

        return

    # --------------------------------------------------------
    # RUNTIME ERROR
    # --------------------------------------------------------

    error_type = result["error_type"]
    error_message = result["message"]
    info = get_error_info(error_type)

    render_card(
        "Runtime error detected",
        (
            f'{render_badge(error_type, "error")}'
            f'<br><br>'
            f'<strong>{escape(result.get("title") or info["title"])}</strong>'
            f'<br><br>'
            f'{escape(error_message)}'
        ),
        "error",
    )

    if result.get("line_number"):
        render_problem_location(
            result["code"],
            result["line_number"],
        )

    render_card(
        "What went wrong",
        escape(result.get("explanation") or info["description"]),
        "normal",
    )

    render_card(
        "Suggested fix",
        escape(result.get("solution") or info["solution"]),
        "normal",
    )

    example = result.get("example") or info.get("example")
    if example:
        render_code(
            example,
            "Example fix",
        )

    # --------------------------------------------------------
    # ML
    # --------------------------------------------------------

    ml_result = result.get("ml") or {
        "available": False,
        "prediction": None,
        "confidence": None,
        "reason": "ML model is unavailable.",
    }

    if ml_result["available"]:
        confidence_text = ""

        if ml_result["confidence"] is not None:
            confidence_text = (
                f'<br><br>'
                f'<span style="color:#7f8b99;">'
                f'Model confidence'
                f'</span>'
                f'<br>'
                f'<strong style="color:#cbbcff;">'
                f'{ml_result["confidence"]:.2f}%'
                f'</strong>'
            )

        render_card(
            "Machine learning analysis",
            (
                f'{render_badge("ML CLASSIFIER", "ai")}'
                f'<br><br>'
                f'<span style="color:#9ba7b5;">'
                f'Predicted error category'
                f'</span>'
                f'<br>'
                f'<strong style="color:#e7edf4; font-size:1rem;">'
                f'{escape(ml_result["prediction"])}'
                f'</strong>'
                f'{confidence_text}'
            ),
            "ai",
        )

    else:
        render_card(
            "Machine learning analysis",
            (
                f'{render_badge("MODEL UNAVAILABLE", "warning")}'
                f'<br><br>'
                f'{escape(ml_result["reason"])}'
            ),
            "warning",
        )

    # --------------------------------------------------------
    # TRACEBACK
    # --------------------------------------------------------

    with st.expander("View full Python traceback"):
        render_code(
            result.get("traceback", ""),
            "Traceback",
        )


# ============================================================
# HEADER
# ============================================================

render_html(
    """
<div class="app-header">
  <div>
    <div class="brand">
      AI Bug <span class="brand-accent">Detective</span>
    </div>
    <div class="subtitle">
      AI-powered Python error detection &amp; debugging assistant
    </div>
  </div>
  <div class="local-status">
    <span class="status-dot"></span>
    Local analysis
  </div>
</div>
"""
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    render_html(
        """
<div style="padding:4px 3px 10px 3px;">
  <div class="sidebar-brand">🐞 AI Bug Detective</div>
  <div class="sidebar-muted" style="margin-top:5px;">Python debugging workspace</div>
</div>
"""
    )

    render_html('<div class="sidebar-section">SAMPLES</div>')

    sample_name = st.selectbox(
        "Choose an example",
        list(SAMPLES.keys()),
        label_visibility="collapsed",
    )

    if st.button(
        "Load Example",
        use_container_width=True,
    ):
        st.session_state.code = SAMPLES[sample_name]
        st.session_state.analysis = None
        st.rerun()

    render_html('<div class="sidebar-section">WORKSPACE</div>')

    if st.button(
        "Clear Code",
        use_container_width=True,
    ):
        st.session_state.code = ""
        st.session_state.analysis = None
        st.rerun()

    render_html('<div class="sidebar-section">MODEL</div>')

    if model is not None:
        model_title = "ML model ready"
        model_text = "error_model.pkl loaded successfully"
        model_indicator = "🟢"
    else:
        model_title = "ML model unavailable"
        model_text = model_status
        model_indicator = "🟠"

    render_html(
        f"""
<div class="model-status">
  <div class="model-status-title">{model_indicator} {escape(model_title)}</div>
  <div class="model-status-text">{escape(model_text)}</div>
</div>
"""
    )

    render_html('<div class="sidebar-section">ABOUT</div>')

    render_html(
        """
<div class="sidebar-muted">
  AI Bug Detective analyzes Python source code, detects syntax and runtime errors, identifies the problem location, and uses a machine-learning classifier to predict the error category.
</div>
"""
    )


# ============================================================
# MAIN WORKSPACE
# ============================================================

left, right = st.columns(
    [1.05, 0.95],
    gap="large",
)


# ============================================================
# CODE EDITOR
# ============================================================

with left:

    render_html('<div class="section-label">SOURCE CODE</div>')

    render_html(
        """
<div class="panel">
  <div class="panel-header">
    <div>
      <div class="panel-title">Python editor</div>
      <div class="panel-subtitle">Write or paste Python code to analyze</div>
    </div>
    <div>
      <span class="badge badge-info">PYTHON</span>
    </div>
  </div>
</div>
"""
    )

# --------------------------------------------------------
    # Preferred editor
    # --------------------------------------------------------

    if CODE_EDITOR_AVAILABLE:

        editor_response = code_editor(
            st.session_state.code,
            lang="python",
            theme="dracula",
            height=430,
            response_mode="blur",
            options={
                "fontSize": 14,
                "fontFamily": "JetBrains Mono, Cascadia Code, Consolas, monospace",
                "showLineNumbers": True,
                "tabSize": 4,
                "wrap": True,
                "scrollBeyondLastLine": False,
                "minimap": {
                    "enabled": False,
                },
                "padding": {
                    "top": 12,
                    "bottom": 12,
                },
            },
        )

        if isinstance(editor_response, dict):
            editor_text = editor_response.get("text")

            if editor_text is not None and editor_text.strip():
               st.session_state.code = editor_text

    else:

        st.session_state.code = st.text_area(
            "Python code",
            value=st.session_state.code,
            height=430,
            label_visibility="collapsed",
        )

    render_html(
        '<div style="color:#7f8b99; font-size:0.68rem; margin-top:8px; padding-left:2px;">Tip: Try the sample programs from the sidebar.</div>'
    )

    analyze_col, clear_col = st.columns([3, 1])

    with analyze_col:

        if st.button(
            "🔍  Analyze Code",
            use_container_width=True,
        ):
            with st.spinner("Analyzing Python code..."):
                st.session_state.analysis = analyze_source(
                    st.session_state.code,
                    model=model,
                )

    with clear_col:

        if st.button(
            "Clear",
            use_container_width=True,
        ):
            st.session_state.code = ""
            st.session_state.analysis = None
            st.rerun()


# ============================================================
# ANALYSIS PANEL
# ============================================================

with right:

    render_html('<div class="section-label">ANALYSIS</div>')

    if st.session_state.analysis is None:

        render_card(
            "Ready to analyze",
            (
                f'{render_badge("READY", "info")}'
                f'<br><br>'
                f'Enter Python code on the left and click '
                f'<strong>Analyze Code</strong>.'
                f'<br><br>'
                f'The system will check syntax, execute the code '
                f'in a controlled environment, identify errors, '
                f'and run the ML classifier.'
            ),
            "normal",
        )

        render_card(
            "Detection pipeline",
            (
                '<strong>01</strong> &nbsp; Syntax analysis'
                '<br><br>'
                '<strong>02</strong> &nbsp; Controlled execution'
                '<br><br>'
                '<strong>03</strong> &nbsp; Error extraction'
                '<br><br>'
                '<strong>04</strong> &nbsp; ML classification'
                '<br><br>'
                '<strong>05</strong> &nbsp; Explanation & suggested fix'
            ),
            "ai",
        )

    else:

        render_analysis(
            st.session_state.analysis
        )


# ============================================================
# PROJECT INFORMATION
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)

with st.expander("About AI Bug Detective"):

    info_col1, info_col2, info_col3 = st.columns(3)

    with info_col1:
        st.markdown(
            """
            **Detection**

            The application first parses Python code using
            Python's AST system and then executes it in a
            controlled subprocess to identify runtime errors.
            """
        )

    with info_col2:
        st.markdown(
            """
            **Machine Learning**

            The trained `error_model.pkl` classifier is used
            to predict the error category from information
            extracted from the detected Python error.
            """
        )

    with info_col3:
        st.markdown(
            """
            **Debugging Assistance**

            The system identifies the problematic line and
            provides a human-readable explanation and
            suggested correction.
            """
        )


# ============================================================
# FOOTER
# ============================================================

render_html(
    """
<div class="app-footer">
  AI Bug Detective · Python Error Detection &amp; Debugging Assistant<br>
  Built with Python · Streamlit · AST · Machine Learning
</div>
"""
)
