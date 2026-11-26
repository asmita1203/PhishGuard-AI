import re
import io
import html
from collections import Counter

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    
    f1_score,
    confusion_matrix,
    classification_report,
)
# ============================================================
# PhishGuard AI — Student Project Starter (approximately 60%)
# Completed: interface, text/CSV upload, URL/email extraction,
# basic heuristic scoring, result table, KPI cards, CSV export.
# Students complete the TODO sections to improve detection.
# ============================================================

st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# ------------------------- CONSTANT UI -------------------------
st.markdown("""
<style>
:root { --pg-bg:#071321; --pg-panel:#10243a; --pg-line:#294762; --pg-cyan:#55d6e8; --pg-mint:#67e8c5; }
.stApp { background: radial-gradient(ellipse at 15% 0%, #15304b 0%, #0b192a 44%, #071321 100%); color:#eef5ff; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#081525 0%,#0c2033 100%); border-right:1px solid #294762; }
[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 { color:#dff8ff; }
h1,h2,h3 { color:#f4f8ff; letter-spacing:-.025em; }
.hero { padding:1.8rem 2rem; border:1px solid #315873; border-radius:22px; background:linear-gradient(115deg,rgba(16,70,94,.92),rgba(19,35,60,.96)); box-shadow:0 12px 36px rgba(0,0,0,.18); margin-bottom:1.15rem; }
.kicker { color:var(--pg-mint); text-transform:uppercase; letter-spacing:.18em; font-size:.72rem; font-weight:800; }
.subtitle { color:#c2d5e8; font-size:1.02rem; line-height:1.65; }
div[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(20,43,66,.96),rgba(12,29,47,.96)); border:1px solid #2d506d; padding:1rem 1.1rem; border-radius:16px; box-shadow:0 5px 18px rgba(0,0,0,.12); }
div[data-testid="stMetricLabel"] { color:#b9cde1; }
div[data-testid="stMetricValue"] { color:#f4fbff; }
.stButton > button, .stDownloadButton > button { border-radius:11px; border:1px solid #39718b; font-weight:700; transition:all .18s ease; }
.stButton > button[kind="primary"] { background:linear-gradient(90deg,#0e7490,#0891b2); border:1px solid #4bd4e8; color:white; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color:#65dff0; transform:translateY(-1px); }
[data-testid="stFileUploader"] section { background:rgba(16,36,58,.72); border:1px dashed #3d6d88; border-radius:14px; }
[data-testid="stDataFrame"] { border:1px solid #2b4964; border-radius:12px; overflow:hidden; }
[data-testid="stAlert"] { border-radius:12px; }
hr { border-color:#29445d; }
.pg-section { padding:1.05rem 1.2rem; margin:.6rem 0 1rem; border:1px solid #31536e; border-radius:16px; background:linear-gradient(110deg,rgba(18,48,72,.95),rgba(13,31,51,.92)); box-shadow:0 8px 22px rgba(0,0,0,.12); }
.pg-section .pg-eyebrow { color:#67e8c5; font-size:.68rem; text-transform:uppercase; letter-spacing:.16em; font-weight:800; margin-bottom:.35rem; }
.pg-section .pg-title { color:#f3f8ff; font-size:1.35rem; font-weight:800; margin:0 0 .3rem; }
.pg-section .pg-desc { color:#b8cde0; font-size:.92rem; margin:0; line-height:1.5; }
.pg-note { padding:.8rem 1rem; border-radius:12px; border:1px solid #31536e; background:rgba(20,47,72,.72); color:#c8d9e9; }
@media (max-width: 700px) { .hero {padding:1.2rem;} .pg-section .pg-title {font-size:1.12rem;} }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <div class="kicker">Detect · Explain · Improve</div>
    <h1 style="margin:.35rem 0 .45rem 0;font-size:2.5rem">🛡️ PhishGuard AI</h1>
    <div class="subtitle">
        A phishing-awareness workbench that screens suspicious URLs and messages,
        explains warning signs, and helps analysts improve their detection rules.
    </div>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Educational screening only: the single-item and batch risk score uses transparent heuristics; Task 7 separately trains a text-classification model. "
    "A low score does not prove a link or message is safe. Do not open suspicious links to test them."
)

# ------------------------- SIDEBAR -------------------------

with st.sidebar:
    st.markdown("## Security workspace")
    st.caption("Analyze a URL, message, or a batch file.")

    input_mode = st.radio(
        "Choose analysis mode",
        ["Analyze one item", "Upload a batch file"]
    )

    st.markdown("---")
    st.caption(
        "Batch files: CSV or TXT. CSV may contain a column "
        "named text, message, url, link, or content."
    )

    st.markdown("---")
    st.markdown("### Improve detection rules")
    st.caption("Adjust the extra detection rules.")

    enable_punycode = st.checkbox(
        "Detect punycode domains", value=True
    )
    punycode_weight = st.slider(
        "Punycode weight", 0, 30, 15
    )

    enable_subdomains = st.checkbox(
        "Detect many subdomains", value=True
    )
    subdomain_weight = st.slider(
        "Subdomain weight", 0, 30, 10
    )

    enable_payment = st.checkbox(
        "Detect gift-card/crypto payments", value=True
    )
    payment_weight = st.slider(
        "Payment rule weight", 0, 40, 20
    )

    enable_sensitive = st.checkbox(
        "Detect sensitive-data requests", value=True
    )
    sensitive_weight = st.slider(
        "Sensitive-data rule weight", 0, 40, 20
    )

# ------------------------- DETECTION ENGINE (COMPLETED BASELINE) -------------------------
URL_PATTERN = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\]\[\"']+")
EMAIL_PATTERN = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "is.gd", "ow.ly", "rb.gy", "cutt.ly", "shorturl.at"
}
SUSPICIOUS_TERMS = [
    "verify", "login", "password", "urgent", "suspend", "suspended",
    "account", "update", "payment", "invoice", "gift", "prize",
    "limited time", "click here", "confirm", "bank", "security alert",
    "unusual activity", "reset"
]

def extract_urls(text):
    """Return URLs detected in a string."""
    return URL_PATTERN.findall(str(text))

def heuristic_scan(text):
    """
    Transparent baseline heuristic. This is not a definitive verdict.
    Returns score, risk label, warning signs, and extracted URLs.
    """
    text = str(text)
    lower = text.lower()
    urls = extract_urls(text)
    score = 0
    reasons = []

    if re.search(r"(?i)\b(urgent|immediately|within \d+ hours|act now|final warning)\b", text):
        score += 15
        reasons.append("Urgency or pressure language")
    if re.search(r"(?i)\b(password|passcode|otp|one.time password|login credentials)\b", text):
        score += 20
        reasons.append("Requests or mentions sensitive credentials")
    if re.search(r"(?i)\b(verify|confirm|suspend|suspended|locked|unusual activity)\b", text):
        score += 15
        reasons.append("Account verification or threat language")
    if re.search(r"(?i)\b(prize|winner|claim reward|free gift|you have won)\b", text):
        score += 15
        reasons.append("Unexpected reward or prize language")
    if re.search(r"(?i)\b(click here|open the link|tap here|download attachment)\b", text):
        score += 10
        reasons.append("Encourages clicking or opening content")

    for url in urls:
        cleaned = url.rstrip(".,;:!?)]}")
        lower_url = cleaned.lower()
        if "@" in lower_url.split("://")[-1].split("/")[0]:
            score += 20
            reasons.append("URL contains an @ sign in its authority section")
        if any(shortener in lower_url for shortener in URL_SHORTENERS):
            score += 15
            reasons.append("Uses a known URL-shortening domain")
        if re.match(r"(?i)^https?://\d{1,3}(?:\.\d{1,3}){3}", cleaned):
            score += 15
            reasons.append("Uses an IP address instead of a typical domain")
        if cleaned.count("-") >= 3:
            score += 10
            reasons.append("URL contains an unusually high number of hyphens")
        if len(cleaned) > 100:
            score += 10
            reasons.append("URL is unusually long")
        if cleaned.lower().startswith("http://"):
            score += 10
            reasons.append("URL uses unencrypted HTTP")
        if any(term in lower_url for term in ["login", "verify", "secure", "account", "password", "update"]):
            score += 10
            reasons.append("URL path or domain contains a sensitive-action keyword")


    # TODO 2 completed: Four additional configurable phishing detection rules

    # Rule 1: Detect punycode domains
    if enable_punycode and punycode_weight > 0 and any(
        "xn--" in url.lower() for url in urls
    ):
        score += punycode_weight
        reasons.append(
            "URL contains a punycode domain that may imitate another domain"
        )

    # Rule 2: Detect URLs with many subdomains/domain labels
    if enable_subdomains and subdomain_weight > 0:
        for url in urls:
            cleaned_url = url.rstrip(".,;:!?)]}")
            host = cleaned_url.split("://", 1)[-1].split("/", 1)[0]
            host = host.split("?", 1)[0].split("#", 1)[0]
            host = host.split("@")[-1].split(":")[0]
            host_parts = host.lower().strip(".").split(".")

            if len(host_parts) >= 5:
                score += subdomain_weight
                reasons.append(
                    "URL contains an unusually large number of domain labels"
                )
                break

    # Rule 3: Detect gift-card or cryptocurrency payment requests
    payment_pattern = (
        r"\b(gift cards?|bitcoin|cryptocurrency|crypto|wallet address)\b"
    )
    payment_request_pattern = (
        r"\b(pay|payment|send|transfer|deposit|payable|demand)\b"
    )

    if (
        enable_payment
        and payment_weight > 0
        and re.search(payment_pattern, text, re.IGNORECASE)
        and re.search(payment_request_pattern, text, re.IGNORECASE)
    ):
        score += payment_weight
        reasons.append(
            "Requests payment using gift cards or cryptocurrency"
        )

    # Rule 4: Detect requests to share sensitive information
    sensitive_data_pattern = (
        r"\b(otp|one.time password|password|passcode|"
        r"bank details|card number|cvv)\b"
    )
    sharing_pattern = (
        r"\b(send|share|provide|reply with|enter|submit|tell us|give us)\b"
    )

    if (
        enable_sensitive
        and sensitive_weight > 0
        and re.search(sensitive_data_pattern, text, re.IGNORECASE)
        and re.search(sharing_pattern, text, re.IGNORECASE)
    ):
        score += sensitive_weight
        reasons.append(
            "Asks the recipient to share sensitive information"
        )

    score = min(score, 100)
    if score >= 60:
        label = "High risk"
    elif score >= 30:
        label = "Suspicious"
    else:
        label = "Lower risk"
    if not reasons:
        reasons.append("No configured warning patterns matched; this does not guarantee safety.")

    # Keep explanations unique and preserve order.
    reasons = list(dict.fromkeys(reasons))
    return {
        "score": score,
        "label": label,
        "reasons": reasons,
        "urls": urls
    }

def find_text_column(dataframe):
    likely = ["text", "message", "email", "url", "link", "content", "body", "subject"]
    lower_map = {str(col).lower().strip(): col for col in dataframe.columns}
    for name in likely:
        if name in lower_map:
            return lower_map[name]
    # Fall back to the first text-like column.
    for col in dataframe.columns:
        if dataframe[col].dtype == "object":
            return col
    return dataframe.columns[0] if len(dataframe.columns) else None

# ------------------------- SINGLE ITEM MODE -------------------------
if input_mode == "Analyze one item":
    st.subheader("🔍 Scan a URL or message")
    item_text = st.text_area(
        "Paste a suspicious URL, email, SMS, or message",
        height=150,
        placeholder="Example: URGENT: Your account is suspended. Verify your password now at http://example.test/login"
    )
    scan_clicked = st.button("Analyze for phishing", type="primary", use_container_width=True)

    if scan_clicked:
        if not item_text.strip():
            st.warning("Enter a URL or message to analyze.")
        else:
            result = heuristic_scan(item_text)
            a, b, c = st.columns(3)
            a.metric("Risk score", f"{result['score']}/100")
            b.metric("Screening result", result["label"])
            c.metric("URLs found", len(result["urls"]))

            if result["label"] == "High risk":
                st.error("High-risk indicators detected. Do not click links or provide information.")
            elif result["label"] == "Suspicious":
                st.warning("Some warning signs were detected. Verify through an independent, trusted channel.")
            else:
                st.info("Fewer configured warning signs were detected. This is not proof the item is safe.")

            st.subheader("Why it was flagged")
            for reason in result["reasons"]:
                st.markdown(f"- {reason}")

            # TODO 1 — STUDENT TASK:
            # Build a visual risk gauge (0 to 100) using Plotly.
            # Requirements:
            #   - Display result['score'] as the gauge value.
            #   - Show a clear title and scale from 0 to 100.
            #   - Use green/amber/red bands for low/medium/high score ranges.
            # Hint: plotly.graph_objects.Indicator with mode="gauge+number".
            
            # TODO 1 completed: Plotly risk gauge
            score = result["score"]

            if score < 30:
                gauge_color = "green"
            elif score < 60:
                gauge_color = "orange"
            else:
                gauge_color = "red"

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=score,
                    number={"suffix": " / 100"},
                    title={"text": "Phishing Risk Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": gauge_color},
                        "steps": [
                            {
                                "range": [0, 30],
                                "color": "#b7f7c1"
                            },
                            {
                                "range": [30, 60],
                                "color": "#ffe29a"
                            },
                            {
                                "range": [60, 100],
                                "color": "#ffaaaa"
                            }
                        ]
                    }
                )
            )

            fig.update_layout(
                height=350,
                margin=dict(l=25, r=25, t=65, b=20)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


            # TODO 2 — STUDENT TASK:
            # Improve the baseline detection logic in heuristic_scan().
            # Add at least 4 extra checks and explain each one in reasons.
            # Ideas:
            #   - Detect lookalike brand spellings or punycode (xn--).
            #   - Detect multiple subdomains or suspicious top-level domains.
            #   - Detect requests to pay by gift card or cryptocurrency.
            #   - Detect mismatches between a claimed brand and the URL domain.
            #   - Add configurable weights and avoid counting the same signal repeatedly.
            # Keep the final score bounded from 0 to 100.
            #
            # Important: explain limitations and avoid treating any one signal
            # (such as HTTPS or a domain suffix) as conclusive evidence.

            if result["urls"]:
                st.subheader("Extracted URLs")
                st.dataframe(pd.DataFrame({"URL": result["urls"]}), use_container_width=True)

# ------------------------- BATCH FILE MODE -------------------------
else:
    st.subheader("📂 Batch scan")
    batch_file = st.file_uploader(
        "Upload CSV or TXT containing URLs/messages",
        type=["csv", "txt"],
        key="batch_upload"
    )

    if batch_file is not None:
        try:
            if batch_file.name.lower().endswith(".csv"):
                batch_df = pd.read_csv(batch_file, low_memory=False)
                text_column = find_text_column(batch_df)
                if text_column is None:
                    st.error("No usable column found.")
                    st.stop()
                batch_df["__scan_text"] = batch_df[text_column].fillna("").astype(str)
            else:
                lines = batch_file.getvalue().decode("utf-8", errors="replace").splitlines()
                batch_df = pd.DataFrame({"message": [line for line in lines if line.strip()]})
                text_column = "message"
                batch_df["__scan_text"] = batch_df[text_column].astype(str)

            # Completed baseline batch scan.
            results = batch_df["__scan_text"].apply(heuristic_scan)
            batch_df["Risk score"] = results.apply(lambda item: item["score"])
            batch_df["Risk label"] = results.apply(lambda item: item["label"])
            batch_df["Warning signs"] = results.apply(lambda item: "; ".join(item["reasons"]))
            batch_df["Extracted URLs"] = results.apply(lambda item: ", ".join(item["urls"]))

            total = len(batch_df)
            high = int((batch_df["Risk label"] == "High risk").sum())
            suspicious = int((batch_df["Risk label"] == "Suspicious").sum())
            low = int((batch_df["Risk label"] == "Lower risk").sum())

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Items scanned", f"{total:,}")
            m2.metric("High risk", f"{high:,}")
            m3.metric("Suspicious", f"{suspicious:,}")
            m4.metric("Lower risk", f"{low:,}")


            st.subheader("Batch scan results")
            st.dataframe(
                batch_df.drop(columns=["__scan_text"]),
                use_container_width=True,
                height=420
            )

            # TODO 3 completed: Plotly risk-label chart
            risk_counts = (
                batch_df["Risk label"]
                .value_counts()
                .reindex(
                    ["High risk", "Suspicious", "Lower risk"],
                    fill_value=0
                )
                .reset_index()
            )

            risk_counts.columns = ["Risk label", "Count"]

            fig = px.bar(
                risk_counts,
                x="Risk label",
                y="Count",
                color="Risk label",
                text="Count",
                title="Phishing Risk Label Distribution",
                color_discrete_map={
                    "High risk": "#ff4b4b",
                    "Suspicious": "#ffb000",
                    "Lower risk": "#21c55d"
                }
            )
        

            fig.update_layout(
                xaxis_title="Risk Category",
                yaxis_title="Number of Items",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


            # TODO 3 — STUDENT TASK:
            # Add a Plotly bar or donut chart showing the count of each
            # Risk label (High risk, Suspicious, Lower risk).
            # Add chart title, clear labels, and useful hover details.

            # TODO 4 — STUDENT TASK:
            # Add a score distribution histogram and allow filtering results
            # by risk label with st.multiselect.
            # Keep all original input columns in the final downloadable output.

            # CSV export is completed.
            
            
            # TODO 4 completed: Risk filter and score histogram

            risk_options = [
                "High risk",
                "Suspicious",
                "Lower risk"
            ]

            selected_risks = st.multiselect(
                "Filter results by risk label",
                options=risk_options,
                default=risk_options,
                key="risk_label_filter"
            )

            filtered_df = batch_df[
                batch_df["Risk label"].isin(selected_risks)
            ]

            st.subheader("Filtered scan results")
            st.caption(
                f"Showing {len(filtered_df)} of {len(batch_df)} items"
            )

            st.dataframe(
                filtered_df.drop(columns=["__scan_text"]),
                use_container_width=True
            )

            
            fig_hist = px.histogram(
                batch_df,
                x="Risk score",
                nbins=10,
                title="Distribution of Phishing Risk Scores",
                labels={
                    "Risk score": "Risk Score (0–100)",
                    "count": "Number of Items"
                },
                color="Risk label",
                color_discrete_map={
                    "High risk": "#ff4b4b",
                    "Suspicious": "#ffb000",
                    "Lower risk": "#21c55d"
                }
            )

            fig_hist.update_layout(
                xaxis_title="Risk Score (0–100)",
                yaxis_title="Number of Items",
                legend_title="Risk Category"
            )

            st.plotly_chart(
                fig_hist,
                use_container_width=True
            )

            export_df = batch_df.drop(columns=["__scan_text"])
            csv_output = export_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ Download scan results as CSV",
                data=csv_output,
                file_name="phishguard_scan_results.csv",
                mime="text/csv"
            )

            # TODO 5 — STUDENT TASK:
            
            # TODO 5 completed: Downloadable HTML Security Report

            # 1. Calculate risk counts and percentages
            total_items = len(batch_df)

            risk_labels = [
                "High risk",
                "Suspicious",
                "Lower risk"
            ]

            report_counts = batch_df["Risk label"].value_counts()

            report_summary = ""
            for risk in risk_labels:
                count = int(report_counts.get(risk, 0))
                percentage = (
                    (count / total_items * 100)
                    if total_items > 0 else 0
                )

                report_summary += f"""
                <tr>
                    <td>{html.escape(risk)}</td>
                    <td>{count}</td>
                    <td>{percentage:.1f}%</td>
                </tr>
                """

            # 2. Find the most frequent warning signs
            warning_counter = Counter()

            for warning_text in batch_df["Warning signs"].fillna(""):
                for warning in str(warning_text).split("; "):
                    warning = warning.strip()
                    if warning:
                        warning_counter[warning] += 1

            if warning_counter:
                warning_rows = ""
                for warning, count in warning_counter.most_common(10):
                    warning_rows += f"""
                    <tr>
                        <td>{html.escape(warning)}</td>
                        <td>{count}</td>
                    </tr>
                    """
            else:
                warning_rows = (
                    "<tr><td colspan='2'>No warning signs found.</td></tr>"
                )

            # 3. Create a table of high-risk items
            high_risk_df = batch_df[
                batch_df["Risk label"] == "High risk"
            ].drop(columns=["__scan_text"], errors="ignore")

            if high_risk_df.empty:
                high_risk_table = (
                    "<p>No items were classified as High risk.</p>"
                )
            else:
                high_risk_table = high_risk_df.to_html(
                    index=False,
                    escape=True,
                    border=0,
                    classes="data-table"
                )

            # 4. Build the HTML report
            report_html = f"""
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport"
                      content="width=device-width, initial-scale=1.0">
                <title>PhishGuard AI Security Report</title>
                <style>
                    body {{
                        font-family: Arial, sans-serif;
                        background: #f4f7fb;
                        color: #1f2937;
                        margin: 0;
                        padding: 25px;
                    }}
                    .container {{
                        max-width: 1100px;
                        margin: auto;
                        background: white;
                        padding: 25px;
                        border-radius: 12px;
                    }}
                    h1, h2 {{ color: #17365d; }}
                    table {{
                        width: 100%;
                        border-collapse: collapse;
                        margin: 15px 0 25px;
                    }}
                    th, td {{
                        padding: 10px;
                        border: 1px solid #d7deea;
                        text-align: left;
                        overflow-wrap: anywhere;
                    }}
                    th {{
                        background: #17365d;
                        color: white;
                    }}
                    tr:nth-child(even) {{ background: #f0f5fa; }}
                    .warning {{
                        background: #fff4d6;
                        padding: 15px;
                        border-left: 5px solid #ffb000;
                    }}
                    .footer {{
                        color: #526174;
                        font-size: 13px;
                        margin-top: 25px;
                    }}
                    @media print {{
                        body {{ background: white; padding: 0; }}
                        .container {{ box-shadow: none; }}
                    }}
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>PhishGuard AI Security Report</h1>
                    <p><strong>Total items scanned:</strong> {total_items}</p>
                    <p><strong>Report type:</strong> Educational phishing screening</p>

                    <h2>Risk Summary</h2>
                    <table>
                        <thead>
                            <tr>
                                <th>Risk Category</th>
                                <th>Number of Items</th>
                                <th>Percentage</th>
                            </tr>
                        </thead>
                        <tbody>
                            {report_summary}
                        </tbody>
                    </table>

                    <h2>Most Frequent Warning Signs</h2>
                    <table>
                        <thead>
                            <tr>
                                <th>Warning Sign</th>
                                <th>Occurrences</th>
                            </tr>
                        </thead>
                        <tbody>
                            {warning_rows}
                        </tbody>
                    </table>

                    <h2>High-Risk Items</h2>
                    {high_risk_table}

                    <h2>Security Disclaimer</h2>
                    <div class="warning">
                        This report uses rule-based heuristic screening for
                        educational purposes. A high score does not prove that
                        an item is malicious, and a low score does not prove
                        that an item is safe. Review results carefully and
                        verify suspicious messages through an independently
                        obtained official contact. Do not open suspicious links.
                    </div>

                    <p class="footer">
                        Generated by PhishGuard AI · Educational use only
                    </p>
                </div>
            </body>
            </html>
            """

            # 5. Add the HTML download button
            st.download_button(
                "Download HTML Security Report",
                data=report_html,
                file_name="phishguard_report.html",
                mime="text/html",
                key="download_html_security_report"
            )

            
            # Create a downloadable HTML security report with:
            #   - Total items scanned and count/percentage by risk label
            #   - Top recurring warning signs
            #   - A table of high-risk items
            #   - A disclaimer that this is heuristic screening, not proof
            #     of maliciousness or safety.
            # Use st.download_button(..., file_name="phishguard_report.html").

        except Exception as error:
            st.error(f"Could not process this file: {error}")

# ------------------------- STUDENT EXTENSION TASKS -------------------------
# TODO 6 — STUDENT EXTENSION:
# Add an "Improve detection rules" section with configurable weights or
# checkboxes for selected warning signals. Explain how each rule changes score.
#
# TODO 7 — STUDENT EXTENSION:
# ================= TASK 7: MACHINE LEARNING =================

st.markdown("---")
st.markdown("""
<div class="pg-section">
  <div class="pg-eyebrow">Model lab · Task 07</div>
  <div class="pg-title">🤖 Train and Evaluate ML Model</div>
  <p class="pg-desc">Upload labeled examples, train the text classifier, and review its performance with evaluation metrics.</p>
</div>
""", unsafe_allow_html=True)

dataset_file = st.file_uploader(
    "Upload a labeled CSV dataset",
    type=["csv"],
    key="ml_dataset_upload"
)

if dataset_file is not None:
    try:
        data = pd.read_csv(
            dataset_file,
            encoding="utf-8-sig"
        )

        # Clean CSV column names
        data.columns = (
            data.columns.astype(str)
            .str.replace("\ufeff", "", regex=False)
            .str.strip()
            .str.lower()
        )

        # Accept common alternative column names from classroom datasets.
        data = data.rename(columns={
            "message": "text",
            "email": "text",
            "content": "text",
            "body": "text",
            "label_for_classroom_discussion": "label",
            "class": "label",
            "target": "label",
            "is_phishing": "label",
        })

        # Validate required columns
        if not {"text", "label"}.issubset(data.columns):
            st.error(
                "CSV must contain 'text' and 'label' columns. "
                f"Found columns: {data.columns.tolist()}"
            )
        else:
            data = data[["text", "label"]].dropna()
            data["text"] = data["text"].astype(str)
            data["label"] = pd.to_numeric(
                data["label"], errors="coerce"
            )
            data = data.dropna(subset=["label"])
            data = data[data["label"].isin([0, 1])]
            data["label"] = data["label"].astype(int)

            st.write("Dataset preview")
            st.dataframe(data.head(10), use_container_width=True)

            st.write("Examples per class")
            st.dataframe(
                data["label"].value_counts().rename_axis("label")
                .reset_index(name="count"),
                use_container_width=True
            )

            if data["label"].nunique() != 2:
                st.error("The dataset must contain both labels 0 and 1.")
            elif data["label"].value_counts().min() < 2:
                st.error("Each label needs at least two examples.")
            else:
                test_size = st.slider(
                    "Test data percentage",
                    min_value=20,
                    max_value=40,
                    value=30,
                    step=5,
                    key="ml_test_size"
                )

                if st.button("Train and Evaluate Model", key="train_evaluate_ml_model"):
                    try:
                        # 1. Split examples into training and testing sets.
                        X_train, X_test, y_train, y_test = train_test_split(
                            data["text"],
                            data["label"],
                            test_size=test_size / 100,
                            random_state=42,
                            stratify=data["label"]
                        )

                        # 2. Build and train the text-classification pipeline.
                        model = Pipeline([
                            ("tfidf", TfidfVectorizer()),
                            ("classifier", LogisticRegression(
                                max_iter=1000,
                                random_state=42
                            ))
                        ])
                        model.fit(X_train, y_train)
                        predictions = model.predict(X_test)

                        # 3. Save the trained pipeline for Task 8 and Task 9.
                        MODEL_PATH = "phishguard_model.joblib"
                        joblib.dump(model, MODEL_PATH)
                        st.success(f"Model trained and saved to {MODEL_PATH}.")

                        # 4. Calculate the metrics from the held-out test set.
                        accuracy = accuracy_score(y_test, predictions)
                        precision = precision_score(
                            y_test, predictions, zero_division=0
                        )
                        recall = recall_score(
                            y_test, predictions, zero_division=0
                        )
                        f1 = f1_score(
                            y_test, predictions, zero_division=0
                        )

                        st.markdown("### 📊 Model Performance Dashboard")
                        st.caption(
                            "Each donut shows the metric score out of 100%. "
                            "Values are calculated from this run's test data."
                        )

                        # 5. Four small-multiple donut charts in a 2 × 2 layout.
                        metrics = [
                            ("Accuracy", accuracy),
                            ("Precision", precision),
                            ("Recall", recall),
                            ("F1-score", f1),
                        ]
                        metric_colors = {
                            "Accuracy": "#55D6E8",
                            "Precision": "#F4B860",
                            "Recall": "#67E8C5",
                            "F1-score": "#A78BFA",
                        }

                        for row_start in range(0, len(metrics), 2):
                            chart_cols = st.columns(2)
                            for chart_col, (metric_name, metric_value) in zip(
                                chart_cols, metrics[row_start:row_start + 2]
                            ):
                                with chart_col:
                                    donut = go.Figure(
                                        data=[go.Pie(
                                            values=[metric_value, max(0.0, 1.0 - metric_value)],
                                            labels=["Score", "Remaining"],
                                            hole=0.72,
                                            sort=False,
                                            direction="clockwise",
                                            marker=dict(colors=[metric_colors[metric_name], "#20364B"]),
                                            textinfo="none",
                                            hovertemplate="%{label}: %{value:.1%}<extra></extra>",
                                            showlegend=False
                                        )]
                                    )
                                    donut.update_layout(
                                        title=dict(text=metric_name, x=0.5, xanchor="center"),
                                        annotations=[dict(
                                            text=f"{metric_value:.1%}",
                                            x=0.5, y=0.5,
                                            font=dict(size=24, color="#F4F7FB"),
                                            showarrow=False
                                        )],
                                        height=250,
                                        margin=dict(l=10, r=10, t=48, b=10),
                                        paper_bgcolor="rgba(0,0,0,0)",
                                        plot_bgcolor="rgba(0,0,0,0)"
                                    )
                                    st.plotly_chart(
                                        donut,
                                        use_container_width=True,
                                        key=f"ml_metric_donut_{metric_name.lower().replace('-', '_')}"
                                    )

                        # 6. Confusion matrix heatmap instead of a plain table.
                        st.markdown("### 🎯 Confusion Matrix")
                        cm = confusion_matrix(y_test, predictions, labels=[0, 1])
                        fig_cm = px.imshow(
                            cm,
                            text_auto=True,
                            x=["Predicted Benign (0)", "Predicted Phishing (1)"],
                            y=["Actual Benign (0)", "Actual Phishing (1)"],
                            color_continuous_scale="Blues",
                            aspect="auto",
                            labels={
                                "x": "Predicted label",
                                "y": "Actual label",
                                "color": "Messages"
                            },
                            title="Actual vs Predicted Results"
                        )
                        fig_cm.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            margin=dict(l=15, r=15, t=60, b=15)
                        )
                        st.plotly_chart(
                            fig_cm,
                            use_container_width=True,
                            key="ml_confusion_matrix_heatmap"
                        )

                        # 7. Correct vs incorrect prediction chart.
                        st.markdown("### ✅ Prediction Summary")
                        correct = int((y_test.to_numpy() == predictions).sum())
                        incorrect = int((y_test.to_numpy() != predictions).sum())
                        result_df = pd.DataFrame({
                            "Result": ["Correct predictions", "Incorrect predictions"],
                            "Count": [correct, incorrect]
                        })
                        fig_results = px.bar(
                            result_df,
                            x="Result",
                            y="Count",
                            color="Result",
                            text="Count",
                            title="Correct vs Incorrect Predictions",
                            color_discrete_map={
                                "Correct predictions": "#67E8C5",
                                "Incorrect predictions": "#FF6B6B"
                            }
                        )
                        fig_results.update_traces(textposition="outside")
                        fig_results.update_layout(
                            showlegend=False,
                            xaxis_title="",
                            yaxis_title="Number of test messages",
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )
                        st.plotly_chart(
                            fig_results,
                            use_container_width=True,
                            key="ml_correct_incorrect_chart"
                        )

                        # 8. Keep the detailed classification report available on demand.
                        with st.expander("View detailed classification report"):
                            st.code(
                                classification_report(
                                    y_test,
                                    predictions,
                                    labels=[0, 1],
                                    target_names=["Benign", "Phishing"],
                                    zero_division=0
                                ),
                                language="text"
                            )

                        # 9. Explain the limits of this educational example.
                        st.info(
                            "Educational demonstration only. With a very small dataset, "
                            "the test set contains few messages and scores can change substantially. "
                            "These results do not establish real-world phishing detection ability."
                        )
                    except Exception as error:
                        st.error(f"Model training failed: {error}")

    except Exception as error:
        st.error(f"Could not read or process the training CSV: {error}")


# Add an optional labeled training dataset workflow (message + label columns).
# Train and evaluate a simple baseline model using a train/test split.
# Report precision, recall, F1-score, and a confusion matrix.
# Avoid training on the test set and document dataset limitations.
#
# TODO 8 — STUDENT EXTENSION:
# Add safe model persistence only if needed, and do not automatically visit,
# open, or fetch submitted URLs.
# TODO 9 — STUDENT EXTENSION:


# ================= TASK 8: SAVE AND LOAD MODEL =================

st.markdown("---")
st.markdown("""
<div class="pg-section">
  <div class="pg-eyebrow">Model persistence · Task 08</div>
  <div class="pg-title">💾 Save and Load Trained Model</div>
  <p class="pg-desc">Load a previously trained model and use it to classify a new message without retraining.</p>
</div>
""", unsafe_allow_html=True)

MODEL_PATH = "phishguard_model.joblib"

if __import__("os").path.exists(MODEL_PATH):
    st.success("A saved model file was found.")
    if st.button("Load Saved Model", key="load_saved_model"):
        try:
            loaded_model = joblib.load(MODEL_PATH)
            st.session_state["phishguard_loaded_model"] = loaded_model
            st.success("Saved model loaded successfully!")
        except Exception as error:
            st.error(f"Could not load the saved model: {error}")

    if "phishguard_loaded_model" in st.session_state:
        st.caption("Loaded model is ready for a test prediction.")
        test_message = st.text_area(
            "Enter a message to test the loaded model",
            key="loaded_model_test_message",
            placeholder="Example: Your account is locked. Send your OTP now."
        )
        if st.button("Predict with Loaded Model", key="predict_loaded_model"):
            if not test_message.strip():
                st.warning("Enter a message first.")
            else:
                try:
                    loaded_model = st.session_state["phishguard_loaded_model"]
                    prediction = int(loaded_model.predict([test_message])[0])
                    if prediction == 1:
                        st.error("Model prediction: Phishing")
                    else:
                        st.success("Model prediction: Benign")
                    st.caption("This is a model prediction, not a guarantee of safety.")
                except Exception as error:
                    st.error(f"Prediction failed: {error}")
else:
    st.info("No saved model found yet. Upload a labeled CSV in Task 7 and click Train and Evaluate Model to create it.")

# ================= TASK 9: TEST SUITE =================

st.markdown("---")
st.markdown("""
<div class="pg-section">
  <div class="pg-eyebrow">Quality checks · Task 09</div>
  <div class="pg-title">🧪 Phishing Detection Test Suite</div>
  <p class="pg-desc">Compare model predictions with known labels and review correct results, false positives, and false negatives.</p>
</div>
""", unsafe_allow_html=True)

test_cases = [
    {
        "text": "Your class schedule has been updated.",
        "actual": 0
    },
    {
        "text": "Thank you for your order. Your receipt is attached.",
        "actual": 0
    },
    {
        "text": "URGENT! Your account is locked. Send your OTP now.",
        "actual": 1
    },
    {
        "text": "Click here to verify your password immediately.",
        "actual": 1
    },
    {
        "text": "You won a free gift! Pay a fee to claim your prize.",
        "actual": 1
    },
    {
        "text": "Please find the project report attached.",
        "actual": 0
    }
]

if st.button("Run Test Suite"):
    try:
        model = joblib.load("phishguard_model.joblib")

        results = []

        for case in test_cases:
            predicted = int(model.predict([case["text"]])[0])
            actual = case["actual"]

            if actual == 0 and predicted == 1:
                outcome = "False Positive"
            elif actual == 1 and predicted == 0:
                outcome = "False Negative"
            elif actual == predicted:
                outcome = "Correct"
            else:
                outcome = "Incorrect"

            results.append({
                "Message": case["text"],
                "Actual": "Phishing" if actual == 1 else "Benign",
                "Predicted": "Phishing" if predicted == 1 else "Benign",
                "Result": outcome
            })

        results_df = pd.DataFrame(results)

        st.subheader("Test Results")
        st.dataframe(results_df, use_container_width=True)

        correct = sum(
            row["Actual"] == row["Predicted"]
            for row in results
        )
        false_positives = sum(
            row["Result"] == "False Positive"
            for row in results
        )
        false_negatives = sum(
            row["Result"] == "False Negative"
            for row in results
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Correct Predictions", f"{correct}/{len(results)}")
        c2.metric("False Positives", false_positives)
        c3.metric("False Negatives", false_negatives)

        st.info(
            "This is a small educational test suite. "
            "Its results do not prove real-world phishing detection accuracy."
        )

    except FileNotFoundError:
        st.error("Saved model not found. Complete Task 8 first.")
    except Exception as error:
        st.error(f"Test suite failed: {error}")


# Add a small synthetic test suite with known benign and suspicious examples.
# Include edge cases and report false positives/false negatives.
#
# TODO 10 — STUDENT EXTENSION:


# ================= TASK 10: PHISHING RESPONSE CHECKLIST =================

st.markdown("---")
st.markdown("""
<div class="pg-section">
  <div class="pg-eyebrow">Security guide · Task 10</div>
  <div class="pg-title">🛡️ How to Respond to Suspected Phishing</div>
  <p class="pg-desc">Follow these practical safety steps if an email, text, or website looks suspicious.</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "If you suspect phishing, do not click links or open attachments."
)

st.markdown("### ✅ Security checklist")

check1 = st.checkbox("Do not click suspicious links or open attachments.")
check2 = st.checkbox("Do not reply or share passwords, OTPs, or bank details.")
check3 = st.checkbox("Report the message to your IT or security team.")
check4 = st.checkbox(
    "Verify the message using an official contact obtained independently."
)
check5 = st.checkbox(
    "If you already shared information, contact your bank or relevant service promptly."
)

completed = sum([check1, check2, check3, check4, check5])

st.progress(completed / 5)
st.write(f"Checklist completed: {completed}/5")

if completed == 5:
    st.success("All security checklist items reviewed!")

# Write a short "How to respond" checklist for users who suspect phishing:
# do not click, do not reply, report to the relevant IT/security team,
# and verify through an independently obtained official contact.

st.markdown("---")
st.caption(
    "PhishGuard AI · Educational phishing triage starter. "
    "Heuristic scores are signals for review, not definitive security verdicts."
)
