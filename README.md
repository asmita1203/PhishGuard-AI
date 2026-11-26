# PhishGuard AI — Student Starter Version

This is an intentionally partially completed Streamlit project. The baseline interface, single-item screening, batch CSV/TXT processing, heuristic risk score, explanations, and CSV result download are implemented. Student work is specified in `TODO` comments inside `app.py`.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Input
- Paste a URL, email, SMS, or message into single-item mode.
- Upload a CSV or TXT file for batch scanning. CSV files work best with a column named `text`, `message`, `email`, `url`, `link`, `content`, `body`, or `subject`.

## Student deliverables
1. Plotly risk gauge.
2. At least four improvements to the heuristic detector.
3. Batch risk-label chart.
4. Score distribution and risk filters.
5. Downloadable HTML report.
6. Configurable detection rules.
7. Optional labeled-data ML workflow with proper train/test evaluation.
8. Test cases and false-positive/false-negative discussion.
9. User response checklist.

## Important safety note
This app does not fetch or open submitted URLs. The baseline is a simple, explainable heuristic and can miss sophisticated phishing or flag legitimate messages. Do not treat the score as a security guarantee. For production use, use an approved threat-intelligence or security platform and follow your organization's data-handling policy.
