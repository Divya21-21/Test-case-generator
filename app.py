"""
app.py
======

Flask backend for the AI-Based Test Case Generator.

Primary routes
--------------
GET  /                     Render the single-page dashboard.
POST /generate             Generate, score, and save a test suite.
GET  /export/csv           Download the selected suite as CSV.
GET  /export/json          Download the selected suite as a JSON report.

Compatibility / dashboard routes
--------------------------------
POST /api/generate
GET  /api/history
GET  /api/runs/<id>
GET  /api/stats
GET  /api/export/csv/<id>
GET  /api/export/json/<id>

Storage is a local SQLite database at data/test_suites.db. The schema is
intentionally small so it is easy to explain during the viva.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # The application still works without python-dotenv.
    pass

from flask import Flask, Response, g, jsonify, render_template, request, session

from ai_engine import generate_test_cases, summarize_test_cases


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

_db_env = os.getenv("DATABASE_PATH", "").strip()
if _db_env:
    DB_PATH = Path(_db_env)
    if not DB_PATH.is_absolute():
        DB_PATH = BASE_DIR / DB_PATH
else:
    DB_PATH = DATA_DIR / "test_suites.db"

DEFAULT_MANUAL_MINUTES_PER_CASE = 6.0

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.getenv("SECRET_KEY", "dev-secret-change-me"),
    MAX_CONTENT_LENGTH=1024 * 1024,  # 1 MB is plenty for requirement text.
    TEMPLATES_AUTO_RELOAD=True,
)
app.json.ensure_ascii = False
app.json.sort_keys = False


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------


def get_db() -> sqlite3.Connection:
    """Return one SQLite connection per Flask request context."""
    if "db" not in g:
        g.db = sqlite3.connect(str(DB_PATH), timeout=10)
        g.db.row_factory = sqlite3.Row
    return g.db


def init_db() -> None:
    """Create the data directory and test_runs table if they do not exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(DB_PATH)) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS test_runs (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                requirement      TEXT    NOT NULL,
                provider         TEXT    NOT NULL,
                created_at       TEXT    NOT NULL,
                generation_ms    INTEGER NOT NULL,
                test_cases_json  TEXT    NOT NULL
            )
            """
        )


@app.teardown_appcontext
def close_db(_exception: BaseException | None = None) -> None:
    """Close the request-scoped database connection, if one was opened."""
    connection = g.pop("db", None)
    if connection is not None:
        connection.close()


def _save_run(
    requirement: str,
    provider: str,
    created_at: str,
    generation_ms: int,
    test_cases: list[dict[str, Any]],
) -> int:
    """Persist a generated suite and return its database ID."""
    connection = get_db()
    cursor = connection.execute(
        """
        INSERT INTO test_runs
            (requirement, provider, created_at, generation_ms, test_cases_json)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            requirement,
            provider,
            created_at,
            int(generation_ms),
            json.dumps(test_cases, ensure_ascii=False),
        ),
    )
    connection.commit()
    return int(cursor.lastrowid)


def _fetch_run(run_id: int) -> sqlite3.Row | None:
    """Fetch a single saved run by ID."""
    return get_db().execute(
        "SELECT * FROM test_runs WHERE id = ?", (run_id,)
    ).fetchone()


def _fetch_latest_run() -> sqlite3.Row | None:
    """Fetch the most recently generated run."""
    return get_db().execute(
        "SELECT * FROM test_runs ORDER BY id DESC LIMIT 1"
    ).fetchone()


def _read_cases(row: sqlite3.Row) -> list[dict[str, Any]]:
    """Decode the stored test_cases_json column safely."""
    try:
        cases = json.loads(row["test_cases_json"])
    except (TypeError, json.JSONDecodeError):
        app.logger.warning("Run %s contains unreadable test-case JSON.", row["id"])
        return []
    return cases if isinstance(cases, list) else []


def _now_iso() -> str:
    """Return a UTC timestamp suitable for storage and display."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def _manual_minutes_per_case() -> float:
    """Read the documented time-saved assumption from the environment."""
    try:
        value = float(
            os.getenv(
                "MANUAL_MINUTES_PER_CASE",
                str(DEFAULT_MANUAL_MINUTES_PER_CASE),
            )
        )
    except (TypeError, ValueError):
        return DEFAULT_MANUAL_MINUTES_PER_CASE
    return value if value > 0 else DEFAULT_MANUAL_MINUTES_PER_CASE


def _format_duration(minutes: float) -> str:
    """Format a duration for the dashboard (seconds, minutes, or hours)."""
    minutes = round(max(0.0, float(minutes)), 1)
    if minutes >= 60:
        hours = int(minutes // 60)
        remainder = int(round(minutes - hours * 60))
        if remainder >= 60:
            hours += 1
            remainder = 0
        return f"{hours}h {remainder}m" if remainder else f"{hours}h"
    if minutes >= 1:
        return f"{minutes:.1f} min"
    return f"{minutes * 60:.0f} sec"


def _metrics_from_counts(
    counts: dict[str, int], generation_ms: float
) -> dict[str, Any]:
    """Build dashboard metrics from test-case counts and generation time.

    Time saved is an explicit estimate:
        max(0, total_cases * minutes_per_case - generation_minutes)
    """
    total = int(counts.get("total", 0))
    per_case = _manual_minutes_per_case()
    manual_minutes = total * per_case
    ai_minutes = max(0.0, float(generation_ms) / 60_000.0)
    saved_minutes = max(0.0, manual_minutes - ai_minutes)

    return {
        "total": total,
        "positive": int(counts.get("positive", 0)),
        "negative": int(counts.get("negative", 0)),
        "boundary": int(counts.get("boundary", 0)),
        "manual_minutes_per_case": round(per_case, 2),
        "estimated_manual_minutes": round(manual_minutes, 1),
        "ai_minutes": round(ai_minutes, 4),
        "estimated_minutes_saved": round(saved_minutes, 1),
        "estimated_time_saved_display": _format_duration(saved_minutes),
    }


def _compute_metrics(
    test_cases: list[dict[str, Any]], generation_ms: float
) -> dict[str, Any]:
    """Compute metrics for one generated suite."""
    return _metrics_from_counts(
        summarize_test_cases(test_cases), generation_ms
    )


def _serialize_run(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a database row into the API/export report shape."""
    test_cases = _read_cases(row)
    return {
        "run_id": row["id"],
        "requirement": row["requirement"],
        "provider": row["provider"],
        "generated_at": row["created_at"],
        "generation_ms": row["generation_ms"],
        "metrics": _compute_metrics(test_cases, row["generation_ms"]),
        "test_cases": test_cases,
    }


def _export_urls(run_id: int) -> dict[str, str]:
    """Return stable download URLs for a saved run."""
    return {
        "csv": f"/export/csv?run_id={run_id}",
        "json": f"/export/json?run_id={run_id}",
    }


# ---------------------------------------------------------------------------
# Export and selection helpers
# ---------------------------------------------------------------------------


def _resolve_export_run(explicit_id: int | None = None) -> sqlite3.Row | None:
    """Resolve which run an export request refers to.

    Priority:
      1. Explicit ID from a path parameter (API alias).
      2. run_id query parameter.
      3. The most recently generated run in this browser session.
      4. The latest run in the database.
    """
    if explicit_id is not None:
        return _fetch_run(explicit_id)

    raw_id = request.args.get("run_id")
    if raw_id is not None:
        try:
            return _fetch_run(int(raw_id))
        except (TypeError, ValueError):
            return None

    session_id = session.get("last_run_id")
    if session_id:
        row = _fetch_run(int(session_id))
        if row is not None:
            return row

    return _fetch_latest_run()


def _csv_safe(value: Any) -> str:
    """Prevent spreadsheet formula injection in exported CSV cells."""
    text = "" if value is None else str(value)
    if text.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + text
    return text


# ---------------------------------------------------------------------------
# Page and generation routes
# ---------------------------------------------------------------------------

init_db()


@app.get("/")
def index():
    """Render the single-page dashboard."""
    return render_template("index.html")


@app.post("/generate")
@app.post("/api/generate")
def generate():
    """Generate, score, save, and return a test suite.

    Accepts JSON: {"requirement": "..."} or an HTML form with the same field.
    """
    payload = request.get_json(silent=True)
    if isinstance(payload, dict):
        raw_requirement = payload.get("requirement") or payload.get("text")
    elif request.form:
        raw_requirement = request.form.get("requirement") or request.form.get(
            "text"
        )
    else:
        raw_requirement = None

    requirement = (
        raw_requirement.strip() if isinstance(raw_requirement, str) else ""
    )
    if not requirement:
        return jsonify(error="Requirement text is required."), 400

    try:
        result = generate_test_cases(requirement)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Test-case generation failed.")
        return (
            jsonify(
                error="Could not generate test cases. "
                "Please check the server log and try again."
            ),
            500,
        )

    test_cases = result["test_cases"]
    metrics = _compute_metrics(test_cases, result["generation_ms"])
    created_at = _now_iso()

    try:
        run_id = _save_run(
            requirement=requirement,
            provider=result["provider"],
            created_at=created_at,
            generation_ms=result["generation_ms"],
            test_cases=test_cases,
        )
    except sqlite3.Error:
        app.logger.exception("Could not save the generated test suite.")
        return (
            jsonify(
                error="Test cases were generated but could not be saved. "
                "Please try again."
            ),
            500,
        )

    # Exports without an explicit run_id use this session value.
    session["last_run_id"] = run_id

    return jsonify(
        {
            "run_id": run_id,
            "requirement": requirement,
            "created_at": created_at,
            "test_cases": test_cases,
            "metrics": metrics,
            "provider": result["provider"],
            "provider_label": result["provider_label"],
            "requested_provider": result["requested_provider"],
            "model": result["model"],
            "offline": result["offline"],
            "fallback_reason": result["fallback_reason"],
            "generation_ms": result["generation_ms"],
            "export_urls": _export_urls(run_id),
        }
    )


# ---------------------------------------------------------------------------
# History and dashboard APIs
# ---------------------------------------------------------------------------


@app.get("/api/runs/<int:run_id>")
def get_run(run_id: int):
    """Return one complete saved suite and its metrics."""
    row = _fetch_run(run_id)
    if row is None:
        return jsonify(error="Test suite not found."), 404

    session["last_run_id"] = run_id
    report = _serialize_run(row)
    report["export_urls"] = _export_urls(run_id)
    return jsonify(report)


@app.get("/api/history")
def get_history():
    """Return summary metadata for recent runs, newest first."""
    limit = request.args.get("limit", default=10, type=int)
    limit = max(1, min(limit or 10, 50))

    rows = get_db().execute(
        """
        SELECT id, requirement, provider, created_at, generation_ms,
               test_cases_json
        FROM test_runs
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()

    runs = []
    for row in rows:
        test_cases = _read_cases(row)
        preview = " ".join(row["requirement"].split())
        if len(preview) > 160:
            preview = f"{preview[:157]}..."
        runs.append(
            {
                "id": row["id"],
                "requirement_preview": preview,
                "provider": row["provider"],
                "created_at": row["created_at"],
                "generation_ms": row["generation_ms"],
                "metrics": _compute_metrics(
                    test_cases, row["generation_ms"]
                ),
                "export_urls": _export_urls(row["id"]),
            }
        )

    return jsonify({"count": len(runs), "runs": runs})


@app.get("/api/stats")
def get_stats():
    """Return aggregated dashboard metrics across all saved runs."""
    rows = get_db().execute(
        "SELECT test_cases_json, generation_ms FROM test_runs"
    ).fetchall()

    counts = {"total": 0, "positive": 0, "negative": 0, "boundary": 0}
    total_generation_ms = 0.0

    for row in rows:
        summary = summarize_test_cases(_read_cases(row))
        for key in counts:
            counts[key] += int(summary.get(key, 0))
        total_generation_ms += int(row["generation_ms"] or 0)

    metrics = _metrics_from_counts(counts, total_generation_ms)
    metrics["total_runs"] = len(rows)
    metrics["average_generation_ms"] = (
        round(total_generation_ms / len(rows), 1) if rows else 0
    )
    return jsonify(metrics)


@app.post("/clear-history")
@app.post("/api/clear-history")
def clear_history():
    """Delete every saved test suite and clear the active-run session pointer."""
    try:
        connection = get_db()
        cursor = connection.execute("DELETE FROM test_runs")
        connection.commit()
    except sqlite3.Error:
        app.logger.exception("Could not clear test history.")
        return (
            jsonify(error="Could not clear history. Please try again."),
            500,
        )

    session.pop("last_run_id", None)
    return jsonify(
        cleared=int(cursor.rowcount or 0),
        message="History cleared successfully.",
    )


# ---------------------------------------------------------------------------
# Export routes
# ---------------------------------------------------------------------------


@app.get("/export/csv")
@app.get("/api/export/csv/<int:run_id>")
def export_csv(run_id: int | None = None):
    """Download a saved suite as a CSV file."""
    row = _resolve_export_run(run_id)
    if row is None:
        return (
            jsonify(
                error="No generated test suite was found. "
                "Generate a suite first."
            ),
            404,
        )

    output = io.StringIO()
    output.write("\ufeff")  # UTF-8 BOM helps Excel display Indian symbols.

    writer = csv.writer(output)
    writer.writerow(
        [
            "Test Case ID",
            "Scenario Title",
            "Description / Pre-requisites",
            "Test Steps",
            "Test Type",
            "Expected Result",
        ]
    )

    for case in _read_cases(row):
        steps = case.get("steps") or []
        if not isinstance(steps, list):
            steps = [steps]
        numbered_steps = "\n".join(
            f"{index}. {step}" for index, step in enumerate(steps, start=1)
        )
        writer.writerow(
            [
                _csv_safe(case.get("id")),
                _csv_safe(case.get("title")),
                _csv_safe(case.get("description")),
                _csv_safe(numbered_steps),
                _csv_safe(case.get("type")),
                _csv_safe(case.get("expected_result")),
            ]
        )

    filename = f"test_suite_{row['id']}.csv"
    return Response(
        output.getvalue(),
        content_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        },
    )


@app.get("/export/json")
@app.get("/api/export/json/<int:run_id>")
def export_json(run_id: int | None = None):
    """Download a saved suite as a formatted JSON report."""
    row = _resolve_export_run(run_id)
    if row is None:
        return (
            jsonify(
                error="No generated test suite was found. "
                "Generate a suite first."
            ),
            404,
        )

    report = _serialize_run(row)
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    filename = f"test_suite_{row['id']}.json"
    return Response(
        payload,
        content_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        },
    )


# ---------------------------------------------------------------------------
# Error handling and local development entry point
# ---------------------------------------------------------------------------


@app.errorhandler(413)
def request_too_large(_error):
    """Return JSON when the 1 MB request limit is exceeded."""
    return jsonify(error="Request is too large."), 413


if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    host = os.getenv("FLASK_HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.getenv("FLASK_PORT", "5000"))
    except (TypeError, ValueError):
        port = 5000

    app.run(host=host, port=port, debug=debug)

