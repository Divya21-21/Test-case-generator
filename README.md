# AI-Based Test Case Generator

**A Case Study Mini-Project**
**Stack:** Python, Flask, Bootstrap 5, SQLite, optional OpenAI / Hugging Face API

---

## 1. Project at a Glance

| Item | Description |
|---|---|
| Problem | Writing test cases from a requirement document is repetitive and time-consuming. |
| Solution | A web tool that accepts a requirement or user story and drafts structured, traceable test cases. |
| AI Layer | OpenAI, Hugging Face, or a built-in rule-based engine when no API key / internet is available. |
| Storage | SQLite database (`data/test_suites.db`) that keeps every generated suite. |
| Output | Positive, negative, and boundary test cases with steps and expected results, exportable as CSV or JSON. |
| Human Role | The generated suite is a **draft**; a tester reviews and refines it before use. |

---

## 2. Why This Project Is Useful

A requirement such as:

> As a registered user, I want to log in with my email and password.

normally leads to many manual test cases: valid login, wrong password, invalid email, empty fields, password length limits, account lockout, and so on. This project turns that requirement into a first-draft table in seconds, while keeping the tester in control.

The project demonstrates the complete flow:

```
Requirement text -> Prompt construction -> LLM / rule-based engine
-> JSON parsing and validation -> Test case table -> SQLite -> CSV / JSON export
```

---

## 3. Core Features

1. **Requirement Input Module** - Paste an SRS paragraph, user story, or acceptance criteria.
2. **AI Test Case Generator Engine** - Sends a structured prompt to the configured provider and parses the response into validated test cases.
3. **Structured Output Table** - Every test case contains:
   - Test Case ID (`TC_001`, `TC_002`, ...)
   - Test Scenario Title
   - Description / Pre-requisites
   - Test Steps
   - Test Type (Positive / Negative / Boundary)
   - Expected Result
4. **Export and Save** - Every run is stored in SQLite and can be downloaded as CSV or JSON.
5. **Dashboard / Metrics** - Total test cases, Positive vs Negative vs Boundary breakdown, average generation time, and estimated manual time saved.

---

## 4. Architecture

```
+-------------------------------------------------------------+
|                        Browser                              |
|  Bootstrap 5 single-page UI (templates/index.html)          |
+------------------------------+------------------------------+
                               | HTTP / JSON
                               v
+-------------------------------------------------------------+
|                      Flask Backend                          |
|                        app.py                               |
|  Routes: /, /api/generate, /api/history, /api/stats,        |
|          /api/export/csv/<id>, /api/export/json/<id>        |
+------------------------------+------------------------------+
                               |
                               v
+-------------------------------------------------------------+
|                     ai_engine.py                            |
|  Prompt builder -> Provider router -> Response parser      |
|  -> Schema validation -> TC ID assignment                  |
+------------+------------------+------------------+----------+
             |                  |                  |
             v                  v                  v
      OpenAI API        Hugging Face API     Rule-based engine
      (optional)        (optional)           (always available)
                                                 |
                                                 v
+-------------------------------------------------------------+
|               SQLite (data/test_suites.db)                  |
|   test_runs: requirement, provider, timestamp, cases JSON   |
+-------------------------------------------------------------+
```

### Request flow

1. The user submits requirement text from the browser.
2. Flask validates the input and calls `ai_engine.generate_test_cases()`.
3. The engine decides which provider to use and builds the prompt.
4. The provider response is parsed as JSON and normalized.
5. The backend assigns sequential IDs (`TC_001`, ...), computes metrics, and saves the run to SQLite.
6. The browser renders the results table, statistic cards, and export buttons.

---

## 5. Project Structure

```
ai-test-case-generator/
|-- app.py                  # Flask routes, validation, SQLite persistence, exports
|-- ai_engine.py            # Prompting, provider clients, parsing, rule-based fallback
|-- templates/
|   `-- index.html          # Bootstrap 5 single-page interface
|-- data/
|   `-- test_suites.db      # Created automatically on first run
|-- requirements.txt
`-- README.md
```

---

## 6. Tech Stack and Justification

| Layer | Technology | Why it was chosen |
|---|---|---|
| Backend | Flask | Small, readable, easy to explain; ideal for a mini-project. |
| AI | OpenAI / Hugging Face / rule-based | Shows a modular architecture and runs without paid keys. |
| Frontend | HTML + Bootstrap 5 (CDN) | Clean UI without a JavaScript build step. |
| Storage | SQLite (`sqlite3` from Python stdlib) | Zero-install, single file, supports real queries. |
| Export | CSV + JSON | CSV opens in Excel; JSON is machine-readable. |
| Config | `python-dotenv` | Keeps API keys out of source code. |

---

## 7. How the AI Engine Works

### 7.1 Prompt construction

The engine builds a system prompt with strict rules and a user prompt containing the requirement. The model is asked to return **only JSON** in this shape:

```json
{
  "test_cases": [
    {
      "title": "Valid login with registered credentials",
      "description": "Preconditions: a registered account exists.",
      "steps": [
        "Open the login page.",
        "Enter a valid email and password.",
        "Click Login."
      ],
      "type": "Positive",
      "expected_result": "The user is redirected to the dashboard."
    }
  ]
}
```

The prompt also asks for coverage of positive, negative, and boundary scenarios.

### 7.2 Provider router

`ai_engine.py` supports four modes, selected with `AI_PROVIDER`:

| Value | Behaviour |
|---|---|
| `auto` (default) | Use OpenAI if `OPENAI_API_KEY` is set, otherwise Hugging Face, otherwise the rule-based engine. |
| `openai` | Use the OpenAI Chat Completions API. |
| `huggingface` | Use the Hugging Face Inference API. |
| `mock` | Use the offline rule-based engine only. |

If an API call fails because of a missing key, network error, rate limit, or malformed response, the engine falls back to the rule-based generator and reports the reason to the UI. **The application therefore always works during a demo, even without internet.** This behaviour is shown in the provider badge.

### 7.3 Parsing and validation

LLM output is not trusted blindly. The parser:

1. Removes Markdown code fences if present.
2. Extracts the JSON array.
3. Validates required fields and allowed test types.
4. Normalizes steps into a list of strings.
5. Assigns sequential IDs (`TC_001`, `TC_002`, ...).
6. Falls back to the rule-based engine if no valid cases can be parsed.

### 7.4 Rule-based fallback (offline mode)

This is not a fake API call. It is a deterministic baseline generator that:

- Splits the requirement into sentences and acceptance criteria.
- Detects common domains and actions (login, registration, search, payment, upload, profile update, password reset).
- Extracts constraints such as password length, attempt limits, amount limits, and required fields.
- Applies templates for positive, negative, and boundary cases.
- Produces the same JSON schema as the LLM providers.

Because it is deterministic, it is ideal for reproducible demos and unit-style checks. Its output is less flexible than a real LLM, which is an honest limitation discussed later.

---

## 8. Test Case Classification

| Type | Meaning | Login Example |
|---|---|---|
| Positive | Valid input and expected happy path. | Correct email and password. |
| Negative | Invalid input or disallowed behaviour. | Wrong password, invalid email, empty fields. |
| Boundary | Values at the edges of an allowed range. | Password of 7, 8, 64, 65 characters when the limit is 8-64. |

IDs are assigned in the order returned by the engine. The UI displays a colored badge for each type so the breakdown is easy to see.

---

## 9. Metrics and "Time Saved"

The dashboard shows:

- Total test cases generated
- Positive / Negative / Boundary counts
- Number of saved runs
- Average generation time
- Estimated time saved

**Formula:**

```
estimated_minutes_saved = max(0, test_case_count * MANUAL_MINUTES_PER_CASE - generation_minutes)
```

`MANUAL_MINUTES_PER_CASE` defaults to `6` and can be changed in `.env`. This is a clearly stated **estimate** for demonstration, not a measured productivity study. The README and viva explanation should say this honestly.

---

## 10. Data Storage

SQLite is used through Python's built-in `sqlite3` module. The database is created automatically.

```sql
CREATE TABLE IF NOT EXISTS test_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    requirement       TEXT    NOT NULL,
    provider          TEXT    NOT NULL,
    created_at        TEXT    NOT NULL,
    generation_ms     INTEGER NOT NULL,
    test_cases_json   TEXT    NOT NULL
);
```

Storing the full test suite as JSON inside a row keeps the schema simple for a mini-project while still allowing history and exports.

### Why SQLite instead of a JSON file?

- No server installation.
- Real transactions and safe concurrent reads.
- Queryable history.
- Still a single portable file (`data/test_suites.db`).
- JSON is still used for the export format.

To reset all saved data, stop the app and delete `data/test_suites.db`; it will be recreated on the next start.

---

## 11. Prerequisites

- Python 3.10 or newer
- `pip`
- Internet access only if you want to use a real LLM provider
- A modern browser

No API key is required for the default offline demo.

---

## 12. Setup and Run

### Windows (PowerShell)

```powershell
cd "C:\Users\ashit\OneDrive\Desktop\SOFTWARE TESTING"

python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

python app.py
```

Open <http://127.0.0.1:5000> in a browser.

### macOS / Linux

```bash
cd ai-test-case-generator

python3 -m venv venv
source venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

python app.py
```

Open <http://127.0.0.1:5000> in a browser.

If port `5000` is already in use, stop the other process or set a different port (see `app.py`).

---

## 13. Optional AI Provider Configuration

Create a `.env` file in the project root **only if** you want to use a real API. The app works without it.

```dotenv
# auto | openai | huggingface | mock
AI_PROVIDER=auto

# OpenAI (optional)
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o-mini

# Hugging Face (optional)
HUGGINGFACE_API_KEY=hf-your-key-here
HUGGINGFACE_MODEL=mistralai/Mistral-7B-Instruct-v0.3

# Metrics assumption: minutes a human needs per test case
MANUAL_MINUTES_PER_CASE=6

# Optional request timeout in seconds
AI_REQUEST_TIMEOUT=45

# Flask and storage settings (defaults shown)
SECRET_KEY=replace-with-a-random-value-for-shared-demos
DATABASE_PATH=data/test_suites.db
FLASK_HOST=127.0.0.1
FLASK_PORT=5000
FLASK_DEBUG=1
```

**Rules:**

- `AI_PROVIDER=auto` picks the first available provider.
- If the selected provider fails, the app falls back to the offline engine and shows the reason.
- Never commit `.env` or paste keys into source code or screenshots.
- If `AI_PROVIDER=mock`, no external request is made at all.
- Keep `FLASK_DEBUG=1` for local development only; switch it off for a shared deployment.
- The default `SECRET_KEY` is only suitable for a local college demo.

For a college demo, the **mock mode is recommended** because it is fast, deterministic, free, and immune to Wi-Fi problems. Show the real API only if the key is available.

---

## 14. Using the Application

1. Start the Flask server.
2. Paste a requirement into the text area, or click one of the sample buttons.
3. Click **Generate Test Cases**.
4. Wait for the progress indicator.
5. Review the generated table and the metric cards.
6. Click **Export CSV** or **Export JSON** to download the suite.
7. Use the history section to reload a previous run.

### Sample requirement for a demo

```text
As a registered user, I want to log in with my email and password so that I can access my account.

Acceptance Criteria:
1. Email must be a valid email address.
2. Password must be at least 8 characters.
3. An error message must be shown for invalid credentials.
4. The account must lock after 5 consecutive failed login attempts.
```

This sample intentionally produces all three test types:

- Positive: valid credentials.
- Negative: invalid email, wrong password, empty fields.
- Boundary: password length 7/8, lockout at 4/5/6 attempts.

---

## 15. Export Formats

### CSV

Columns: `Test Case ID`, `Scenario Title`, `Description / Pre-requisites`, `Test Steps`, `Test Type`, `Expected Result`.

Steps are joined inside one cell with numbered line breaks so the file remains valid CSV and opens cleanly in Excel.

### JSON

```json
{
  "run_id": 1,
  "requirement": "As a registered user ...",
  "provider": "mock",
  "generated_at": "2026-11-03T10:30:00",
  "generation_ms": 180,
  "metrics": {
    "total": 10,
    "positive": 1,
    "negative": 5,
    "boundary": 4,
    "estimated_minutes_saved": 60.0
  },
  "test_cases": [
    {
      "id": "TC_001",
      "title": "Valid login with registered credentials",
      "description": "Preconditions: a registered account exists.",
      "steps": ["Open the login page.", "Enter valid credentials.", "Click Login."],
      "type": "Positive",
      "expected_result": "The user is redirected to the dashboard."
    }
  ]
}
```

---

## 16. API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Serve the single-page UI. |
| `POST` | `/generate` | Generate, score, and save a test suite. Body: `{ "requirement": "..." }`. |
| `POST` | `/api/generate` | Alias of `/generate`. |
| `GET` | `/export/csv` | Download the selected, session, or latest suite as CSV. Optional `?run_id=<id>`. |
| `GET` | `/export/json` | Download the selected, session, or latest suite as a JSON report. Optional `?run_id=<id>`. |
| `GET` | `/api/history` | List saved runs (newest first). |
| `POST` | `/clear-history` | Delete all saved runs from SQLite. Used by the Clear History button. |
| `POST` | `/api/clear-history` | Alias of `/clear-history`. |
| `GET` | `/api/runs/<id>` | Load one saved run. |
| `GET` | `/api/stats` | Aggregated dashboard metrics. |
| `GET` | `/api/export/csv/<id>` | Download a specific run as CSV. |
| `GET` | `/api/export/json/<id>` | Download a specific run as JSON. |

Example request:

```bash
curl -X POST http://127.0.0.1:5000/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"requirement\": \"As a user, I want to reset my password using my email.\"}"
```

Example error response:

```json
{
  "error": "Requirement text is required."
}
```

HTTP status codes used: `200` success, `400` invalid input, `404` missing run, `500` unexpected server error.

---

## 17. Five-Minute Demo Script for the Professor

1. **Introduce the problem (30 s).** "Testers manually convert requirements into test cases. It is repetitive and easy to miss negative and boundary cases."
2. **Show the architecture diagram (45 s).** Point out the Flask backend, the provider router, the optional LLM, the offline fallback, and SQLite.
3. **Paste the login requirement (30 s).** Generate the suite.
4. **Walk through the table (60 s).** Highlight one positive, one negative, and one boundary case. Explain why each exists.
5. **Show the metrics (30 s).** Total cases, type breakdown, and the time-saved estimate. State that it is an estimate with a documented assumption.
6. **Export the CSV (30 s).** Open it in Excel to prove the file is usable.
7. **Show persistence (30 s).** Reload the page and open a previous run from history.
8. **Explain the offline fallback (45 s).** "The project does not depend on a paid API. The rule-based engine provides a deterministic baseline, and the same JSON contract is used by all providers."
9. **Close with honesty and future scope (30 s).** "The AI produces a draft; a human must review it. Next steps are traceability to requirement IDs, coverage metrics, and integration with a test management tool."

---

## 18. Viva Questions and Model Answers

**Q1. What exactly is an LLM?**
A large language model is a neural network trained on large text corpora to predict the next token. Given a prompt, it produces a likely continuation. We use that ability to transform a requirement into a structured draft, but we validate the output because it is probabilistic.

**Q2. Why did you use an API instead of training a model?**
Training or fine-tuning a model needs a large dataset, GPU time, and evaluation effort that are out of scope for a mini-project. A pretrained model through an API plus prompt engineering demonstrates the same integration pattern at low cost.

**Q3. What is prompt engineering in this project?**
We supply a system prompt that defines the role, allowed test types, required JSON schema, and rules. The user prompt contains the requirement. We also ask for positive, negative, and boundary coverage. This reduces ambiguity in the output.

**Q4. What happens if the AI returns invalid JSON?**
The parser strips code fences, extracts the array, validates each field, and normalizes the data. If nothing valid remains, the engine falls back to the rule-based generator and reports the fallback reason instead of crashing.

**Q5. Are the test cases guaranteed to be correct?**
No. AI-generated cases can be incomplete or wrong. The tool produces a draft; a human tester reviews it. This is why the UI labels the provider and why the README states the limitations.

**Q6. What is the difference between positive, negative, and boundary testing?**
Positive testing uses valid inputs to confirm the expected behaviour. Negative testing uses invalid or missing inputs to confirm graceful failure. Boundary testing checks values at and just outside the edges of valid ranges.

**Q7. Give a boundary value example from your demo.**
If the password must be at least 8 characters, test 7 characters (invalid boundary), 8 characters (valid boundary), and a very long password near the maximum. If lockout happens after 5 failures, test 4, 5, and 6 attempts.

**Q8. How is the "time saved" value calculated?**
`max(0, number_of_cases * 6 minutes - actual_generation_minutes)`. Six minutes per case is a configurable assumption. We clearly present it as an estimate, not a measured study.

**Q9. Why store data in SQLite?**
It is serverless, file-based, and built into Python, yet supports transactions and SQL queries. It is more robust than rewriting a JSON file and still zero-configuration for a demo.

**Q10. Why not just store everything in localStorage?**
localStorage is client-side and tied to one browser. SQLite keeps a server-side history that supports exports, multiple runs, and future multi-user support.

**Q11. How would you test the test-case generator itself?**
Check that the response always respects the schema, IDs are unique and sequential, every case has non-empty steps, at least one positive and one negative case appears for a typical story, exports parse correctly, and invalid input returns HTTP 400. Those checks can be automated later with pytest.

**Q12. What are the security considerations?**
API keys live in environment variables and never reach the browser. Input length is validated. Errors are handled without exposing stack traces to the user. Users are warned not to paste confidential requirements into a third-party API without approval.

**Q13. Why Flask rather than FastAPI or Django?**
Flask has minimal boilerplate and a gentle learning curve, which suits a small college project. FastAPI would be a good choice for a larger API-first system; Django is heavier than necessary here.

**Q14. What is traceability and why does it matter?**
Traceability links each test case to the requirement it verifies. Our IDs (`TC_001`, ...) and saved requirement text are the first step. A future version can add explicit requirement IDs and a traceability matrix.

**Q15. What is the biggest limitation of the project?**
The generator does not prove coverage. It drafts cases based on the text and the model's prior knowledge, so it can miss domain-specific rules. A human review and a coverage review are still required.

**Q16. How would you scale this for a real team?**
Replace SQLite with PostgreSQL, add authentication and per-user projects, queue LLM calls with a background worker, cache results, add rate limiting, and integrate with tools such as Jira or TestRail. The provider abstraction already isolates the AI vendor.

**Q17. What did you learn about software testing from building this?**
Writing good test cases requires structured thinking about valid input, invalid input, boundaries, and expected results. Automating the draft does not remove the need for test design; it shifts human effort toward review and coverage.

---

## 19. Software Testing Concepts Demonstrated

| Concept | Where it appears |
|---|---|
| Functional / black-box testing | Test cases are derived from requirements without looking at implementation. |
| Positive and negative testing | Classification is part of every generated case. |
| Boundary value analysis | The rule-based engine detects numeric limits; the LLM prompt requests boundary cases. |
| Equivalence partitioning | Invalid and valid input classes are represented by separate cases. |
| Test scenario vs test case | Scenario title is high-level; steps and expected result make it executable. |
| Traceability | Requirement text is stored with the suite; IDs identify each case. |
| Regression suite storage | SQLite keeps previous runs and exports for reuse. |
| Test design review | Human review is an explicit part of the workflow. |
| Non-functional scope | Not covered; a future extension could add performance or security test generation. |

---

## 20. Limitations and Honest Claims

- The AI output is a **draft**, not a certified test suite.
- The time-saved figure is an **estimate**, not a controlled productivity measurement.
- The offline rule-based engine covers common patterns and is intentionally simpler than an LLM.
- The project has no user accounts or authentication; it is designed for local demonstration.
- The tool does not calculate requirement coverage automatically.
- LLM APIs can fail, rate-limit, or change; the fallback keeps the demo running but does not make the LLM result deterministic.
- Sending confidential requirements to an external API may violate policy; use mock mode for sensitive material.

---

## 21. Future Scope

1. Requirement IDs, traceability matrix, and coverage percentage.
2. Test data generation (valid and invalid data sets per field).
3. Test management integration (Jira, TestRail, Azure DevOps).
4. Automated test script generation (Selenium or Playwright skeletons).
5. Multi-user accounts and project workspaces.
6. PDF report with a professional cover page and summary.
7. Automated pytest suite for the generator and API.
8. Confidence scoring and duplicate-case detection.
9. Prompt templates for different methodologies (Agile, BDD/Gherkin).
10. Caching identical requirements to reduce API cost.

---

## 22. Troubleshooting

| Problem | Solution |
|---|---|
| `python` is not recognised | Install Python 3.10+ and enable "Add Python to PATH". Try `py` instead of `python`. |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same terminal. |
| `ModuleNotFoundError: flask` | Activate the virtual environment and run `pip install -r requirements.txt`. |
| Port 5000 is in use | Stop the other process or change the port in `app.py`. |
| Generation falls back to mock unexpectedly | Check the provider badge and the server log. The API key, network, quota, or response format may be the cause. |
| CSV looks wrong in Excel | Use the exported file directly; it is written with UTF-8 BOM for Excel compatibility. |
| `database is locked` | Close other processes using the database and restart the app. |
| No API key available | This is expected; leave `AI_PROVIDER=auto` or set `AI_PROVIDER=mock`. |

---

## 23. Suggested Team Split for the Viva

| Member | Responsibility |
|---|---|
| Member 1 | Problem statement, architecture, and provider flow. |
| Member 2 | Live demo: generate cases and explain positive, negative, and boundary examples. |
| Member 3 | Backend and database: Flask routes, SQLite schema, exports. |
| Member 4 | Testing concepts, limitations, and future scope. |

Every member should be able to run the project and explain the fallback path, because that is the most common viva question.

---

## 24. Academic Integrity Note

This project uses AI to assist test design. It does not claim that AI replaces testers. The README documents assumptions, limitations, and the human review step so the evaluation reflects the true scope of the work. All API keys are supplied by the user and are not included in the repository.
