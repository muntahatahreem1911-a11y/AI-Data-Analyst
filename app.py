import os
import uuid
import threading
from contextvars import ContextVar
import pandas as pd
import google.generativeai as genai
import matplotlib
import matplotlib.pyplot as plt
import io
import base64
import hashlib
import json
from flask import Flask, request, jsonify, make_response
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

# ---- simple on-disk response cache ----
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def _cache_key(filename: str, columns_info: str, question: str, row_count: int) -> str:
    # row_count is included so two different users' files that happen to
    # share a filename and column set (e.g. both named "data.csv") don't
    # collide on a cached answer meant for different underlying data.
    raw = f"{filename}|{columns_info}|{row_count}|{question}"
    return hashlib.sha256(raw.encode()).hexdigest()

def cache_get(key: str):
    path = os.path.join(CACHE_DIR, f"{key}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def cache_set(key: str, value: dict):
    path = os.path.join(CACHE_DIR, f"{key}.json")
    with open(path, "w") as f:
        json.dump(value, f)

app = Flask(__name__)

# The frontend runs on a different domain once deployed (e.g. Vercel vs Render),
# so CORS must allow that specific origin and allow credentials (cookies) —
# a wildcard origin ("*") cannot be combined with credentials.
# Set FRONTEND_ORIGIN in your backend's environment once you know the deployed
# frontend URL, e.g. FRONTEND_ORIGIN=https://your-app.vercel.app
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")
CORS(app, resources={r"/*": {"origins": FRONTEND_ORIGIN}}, supports_credentials=True)

SESSION_COOKIE_NAME = "session_id"

# ---- per-user session storage ----
# Each visitor gets their own uploaded dataframe instead of everyone sharing
# one global dict. SESSIONS maps a random session id (stored in a cookie) to
# that visitor's {"df": ..., "filename": ...}. _current_session is a
# contextvar so the tool functions below (run_pandas_query, generate_chart,
# etc.) can read "the current request's data" without needing a session_id
# parameter threaded through them — which matters because Gemini's automatic
# function calling builds its tool schema from these functions' signatures,
# and adding a session_id param would expose it to the model as something it
# needs to fill in.
SESSIONS: dict[str, dict] = {}
_sessions_lock = threading.Lock()
_current_session: ContextVar[dict] = ContextVar("current_session")

def get_session_data() -> dict:
    """Returns the uploaded-data dict for whichever user made the current request."""
    return _current_session.get()

@app.before_request
def _load_session():
    session_id = request.cookies.get(SESSION_COOKIE_NAME)
    if not session_id or session_id not in SESSIONS:
        session_id = str(uuid.uuid4())
    with _sessions_lock:
        SESSIONS.setdefault(session_id, {"df": None, "filename": None})
        session_data = SESSIONS[session_id]
    _current_session.set(session_data)
    request.session_id = session_id  # stashed so after_request can set the cookie

@app.after_request
def _save_session_cookie(response):
    session_id = getattr(request, "session_id", None)
    if session_id:
        # SameSite=None + Secure is required for cross-domain cookies (frontend
        # and backend on different hosts) and only works over HTTPS in
        # production. Locally over http://localhost this still works in most
        # browsers during development.
        response.set_cookie(
            SESSION_COOKIE_NAME,
            session_id,
            httponly=True,
            samesite="None",
            secure=os.getenv("FLASK_ENV") == "production",
            max_age=60 * 60 * 24,  # 1 day
        )
    return response
def run_pandas_query(code: str) -> dict:
    """
    Executes a pandas expression against the currently loaded dataframe and returns the result.
    'code' should be a single Python expression using the variable name 'df' 
    (e.g. "df['Country'].value_counts().head(5)").
    """
    if get_session_data()["df"] is None:
        return {"error": "No data has been uploaded yet."}

    try:
        df = get_session_data()["df"]
        # Evaluate the expression safely with limited scope
        result = eval(code, {"df": df, "pd": pd}, {})

        # Convert result to something JSON-serializable
        if hasattr(result, "to_dict"):
            result = result.to_dict()
        elif hasattr(result, "tolist"):
            result = result.tolist()

        return {"result": str(result)[:3000]}  # cap length to avoid huge responses
    except Exception as e:
        return {"error": f"Error executing query: {str(e)}"}
matplotlib.use("Agg")  # non-interactive backend, needed for server environments


def generate_chart(code: str, chart_title: str, chart_type: str = "bar") -> dict:
    """
    Executes pandas code that produces a Series or DataFrame suitable for charting,
    then generates a chart from it and returns it as a base64-encoded image.
    'code' should be a single Python expression using 'df'
    (e.g. "df.groupby('Country')['Quantity'].sum().sort_values(ascending=False).head(10)").
    'chart_type' should be one of: "bar", "line", "pie", "scatter".
    Use "bar" for comparisons/rankings, "line" for trends over time,
    "pie" for proportions/percentages, "scatter" for relationships between two numeric columns.
    """
    if get_session_data()["df"] is None:
        return {"error": "No data has been uploaded yet."}

    try:
        df = get_session_data()["df"]
        result = eval(code, {"df": df, "pd": pd}, {})

        fig, ax = plt.subplots(figsize=(8, 5))

        if chart_type == "bar":
            result.plot(kind="bar", ax=ax, color="#c8502a")
            plt.xticks(rotation=45, ha="right")

        elif chart_type == "line":
            result.plot(kind="line", ax=ax, color="#c8502a", marker="o")
            plt.xticks(rotation=45, ha="right")

        elif chart_type == "pie":
            result.plot(kind="pie", ax=ax, autopct="%1.1f%%")
            ax.set_ylabel("")

        elif chart_type == "scatter":
            # expects result to be a DataFrame with exactly 2 numeric columns
            cols = result.columns[:2]
            ax.scatter(result[cols[0]], result[cols[1]], color="#c8502a", alpha=0.6)
            ax.set_xlabel(cols[0])
            ax.set_ylabel(cols[1])

        else:
            return {"error": f"Unsupported chart_type: {chart_type}"}

        ax.set_title(chart_title)
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode("utf-8")

        return {"chart_image": image_base64, "message": f"{chart_type.title()} chart generated successfully"}
    except Exception as e:
        return {"error": f"Error generating chart: {str(e)}"}
def clean_data(action: str) -> dict:
    """
    Cleans the currently loaded dataframe. 'action' should be one of:
    - "summary": report missing values, duplicates, and data type issues (no changes made)
    - "drop_duplicates": removes duplicate rows
    - "fill_missing": fills missing numeric values with column mean, missing text with 'Unknown'
    - "drop_missing": removes rows with any missing values
    Changes persist for the rest of the session.
    """
    if get_session_data()["df"] is None:
        return {"error": "No data has been uploaded yet."}

    df = get_session_data()["df"]

    try:
        if action == "summary":
            missing = df.isnull().sum()
            missing = missing[missing > 0].to_dict()
            dupes = int(df.duplicated().sum())
            return {
                "missing_values": missing,
                "duplicate_rows": dupes,
                "total_rows": len(df)
            }

        elif action == "drop_duplicates":
            before = len(df)
            df = df.drop_duplicates()
            get_session_data()["df"] = df
            return {"message": f"Removed {before - len(df)} duplicate rows.", "rows_remaining": len(df)}

        elif action == "fill_missing":
            for col in df.columns:
                if df[col].dtype in ["float64", "int64"]:
                    df[col] = df[col].fillna(df[col].mean())
                else:
                    df[col] = df[col].fillna("Unknown")
            get_session_data()["df"] = df
            return {"message": "Missing values filled.", "rows": len(df)}

        elif action == "drop_missing":
            before = len(df)
            df = df.dropna()
            get_session_data()["df"] = df
            return {"message": f"Removed {before - len(df)} rows with missing values.", "rows_remaining": len(df)}

        else:
            return {"error": f"Unknown action: {action}"}
    except Exception as e:
        return {"error": str(e)} 
def detect_patterns(focus: str = "general") -> dict:
    """
    Scans the dataframe for notable patterns: outliers in numeric columns, 
    strong correlations between numeric columns, and highly skewed distributions.
    'focus' can be "general" (scan everything) or a specific column name to focus on.
    """
    if get_session_data()["df"] is None:
        return {"error": "No data has been uploaded yet."}

    df = get_session_data()["df"]
    numeric_df = df.select_dtypes(include=["float64", "int64"])

    findings = {"outliers": {}, "correlations": [], "skewed_columns": []}

    try:
        cols_to_check = numeric_df.columns if focus == "general" else [focus]

        for col in cols_to_check:
            if col not in numeric_df.columns:
                continue
            mean = numeric_df[col].mean()
            std = numeric_df[col].std()
            if std == 0 or pd.isna(std):
                continue
            z_scores = (numeric_df[col] - mean) / std
            outlier_count = int((z_scores.abs() > 3).sum())
            if outlier_count > 0:
                findings["outliers"][col] = outlier_count

            skew = numeric_df[col].skew()
            if abs(skew) > 1:
                findings["skewed_columns"].append({"column": col, "skew": round(float(skew), 2)})

        if len(numeric_df.columns) > 1:
            corr = numeric_df.corr()
            for i in range(len(corr.columns)):
                for j in range(i + 1, len(corr.columns)):
                    val = corr.iloc[i, j]
                    if abs(val) > 0.7 and not pd.isna(val):
                        findings["correlations"].append({
                            "columns": [corr.columns[i], corr.columns[j]],
                            "correlation": round(float(val), 2)
                        })

        return findings
    except Exception as e:
        return {"error": str(e)}  
def generate_report() -> dict:
    """
    Runs a full automated first-pass analysis: dataset overview, data quality summary,
    key patterns, and basic statistics for all numeric columns. Use this when the user
    asks for a "report", "summary", "overview", or "analyze everything".
    """
    if get_session_data()["df"] is None:
        return {"error": "No data has been uploaded yet."}

    df = get_session_data()["df"]

    try:
        overview = {
            "rows": len(df),
            "columns": list(df.columns),
            "column_types": {col: str(dtype) for col, dtype in df.dtypes.items()}
        }

        quality = clean_data("summary")

        patterns = detect_patterns("general")

        numeric_df = df.select_dtypes(include=["float64", "int64"])
        stats = {}
        for col in numeric_df.columns:
            stats[col] = {
                "mean": round(float(numeric_df[col].mean()), 2),
                "min": round(float(numeric_df[col].min()), 2),
                "max": round(float(numeric_df[col].max()), 2)
            }

        return {
            "overview": overview,
            "data_quality": quality,
            "patterns": patterns,
            "numeric_stats": stats
        }
    except Exception as e:
        return {"error": str(e)}                   
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

tools = [run_pandas_query, generate_chart, clean_data, detect_patterns, generate_report]

# Ordered list of models to try, based on your rate-limit page (free tier).
# gemini-3.7-flash is maxed out (5/5 RPM, 20/20 RPD) so it's deliberately
# left out — these below all show 0 usage with real headroom as of last check.
# Re-check aistudio.google.com/rate-limit -> "All models" periodically since
# usage shifts as you test.
MODEL_NAMES = [
    "gemini-2.5-flash",       # 0/5 RPM, 0/250K TPM, 0/20 RPD
    "gemini-3-flash",         # 0/5 RPM, 0/250K TPM, 0/20 RPD
    "gemini-2.5-flash-lite",  # 0/10 RPM, 0/250K TPM, 0/20 RPD - more RPM room
]

SYSTEM_INSTRUCTION = """You are a helpful AI data analyst.

You have access to two tools:
1. run_pandas_query — executes pandas code against a dataframe called 'df' and returns the result as text.
2. generate_chart — executes pandas code that produces a Series or DataFrame, generates a chart from it, and returns it as an image.
   Choose chart_type based on the question:
   - "bar" for comparisons or rankings (e.g. top N categories)
   - "line" for trends over time
   - "pie" for proportions or percentage breakdowns
   - "scatter" for relationships between two numeric columns
3. clean_data — cleans the dataset. Use action="summary" to check for missing values/duplicates 
   before deep analysis, or when the user asks about data quality. Use "drop_duplicates", 
   "fill_missing", or "drop_missing" when the user explicitly asks you to clean the data.
   Always tell the user what changed.
4. detect_patterns — proactively scans the data for outliers, strong correlations between 
   numeric columns, and skewed distributions. Use this when the user asks something open-ended 
   like "anything interesting in this data?" or "find patterns" or "any anomalies?". 
   Explain findings in plain English — don't just repeat the numbers, say what they might mean.
5. generate_report — runs a full automated analysis in one step: overview, data quality,
   patterns, and key statistics all at once. Use this when the user asks for a "report",
   "summary", "overview of everything", or similar broad requests. Present the results as
   a well-organized summary with clear sections, not a raw data dump."""

_model_cache = {}

def get_model(model_name: str):
    """Lazily build and cache a GenerativeModel instance per model name."""
    if model_name not in _model_cache:
        _model_cache[model_name] = genai.GenerativeModel(
            model_name=model_name,
            tools=tools,
            system_instruction=SYSTEM_INSTRUCTION,
        )
    return _model_cache[model_name]

def is_rate_limit_error(e: Exception) -> bool:
    msg = str(e).lower()
    return "429" in msg or "quota" in msg or "rate limit" in msg or "resource_exhausted" in msg

def send_with_fallback(prompt: str, columns_info: str):
    """
    Tries each model in MODEL_NAMES in order. On a rate-limit/quota error,
    moves on to the next model instead of failing the request.
    """
    last_error = None
    for model_name in MODEL_NAMES:
        try:
            model = get_model(model_name)
            chat = model.start_chat(enable_automatic_function_calling=True)
            response = chat.send_message(prompt)
            return response, chat, model_name
        except Exception as e:
            last_error = e
            if is_rate_limit_error(e):
                continue  # try next model
            raise  # some other error, don't mask it
    raise RuntimeError(f"All models exhausted. Last error: {last_error}")

@app.route("/")
def home():
    return "AI Data Analyst Agent backend is running."

@app.route("/upload", methods=["POST"])
def upload_csv():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        if file.filename.endswith(".csv"):
            df = pd.read_csv(file)
        elif file.filename.endswith((".xlsx", ".xls")):
            df = pd.read_excel(file)
        else:
            return jsonify({"error": "Unsupported file type. Use .csv or .xlsx"}), 400
        get_session_data()["df"] = df
        get_session_data()["filename"] = file.filename

        return jsonify({
            "message": "File uploaded successfully",
            "filename": file.filename,
            "rows": len(df),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
@app.route("/ask", methods=["POST"])
def ask():
    if get_session_data()["df"] is None:
        return jsonify({"error": "Please upload a file first."}), 400

    data = request.get_json()
    question = data.get("question", "")
    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        columns_info = ", ".join(get_session_data()["df"].columns)
        filename = get_session_data()["filename"] or ""
        row_count = len(get_session_data()["df"])

        # Note: charts and other side effects aren't re-run on a cache hit,
        # so caching is most useful for repeated text questions (e.g. while
        # testing the same question against the same uploaded file).
        key = _cache_key(filename, columns_info, question, row_count)
        cached = cache_get(key)
        if cached is not None:
            cached["cached"] = True
            return jsonify(cached)

        prompt = f"The dataframe 'df' has these columns: {columns_info}.\n\nQuestion: {question}"
        response, chat, model_used = send_with_fallback(prompt, columns_info)

        # Check if a chart was generated during this exchange
        chart_image = None
        for content in chat.history:
            for part in content.parts:
                if hasattr(part, "function_response") and part.function_response:
                    resp_dict = type(part.function_response).to_dict(part.function_response)
                    output = resp_dict.get("response", {})
                    if "chart_image" in output:
                        chart_image = output["chart_image"]

        result = {"answer": response.text, "model_used": model_used}
        if chart_image:
            result["chart_image"] = chart_image

        # Don't cache chart responses (they'd serve a stale image for new questions
        # against different data) or overly long payloads.
        if not chart_image:
            cache_set(key, result)

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
from flask import send_file
import tempfile

@app.route("/export", methods=["GET"])
def export_data():
    if get_session_data()["df"] is None:
        return jsonify({"error": "No data has been uploaded yet."}), 400

    try:
        df = get_session_data()["df"]
        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        df.to_csv(temp.name, index=False)
        temp.close()

        original_name = get_session_data()["filename"] or "data"
        export_name = f"cleaned_{original_name.rsplit('.', 1)[0]}.csv"

        return send_file(temp.name, as_attachment=True, download_name=export_name, mimetype="text/csv")
    except Exception as e:
        return jsonify({"error": str(e)}), 500        
if __name__ == "__main__":
    # Local development only. In production, Render (or wherever this is
    # deployed) runs it via gunicorn instead of this __main__ block —
    # see the Procfile. debug=True here is fine locally but must never
    # run in production (it exposes a live Python debugger/console).
    port = int(os.getenv("PORT", 5000))
    debug_mode = os.getenv("FLASK_ENV") != "production"
    app.run(port=port, debug=debug_mode)