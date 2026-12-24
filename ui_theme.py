"""Shared look of all AI Sentinel pages."""

CUSTOM_CSS = """
<style>
[data-testid="stAppViewContainer"], [data-testid="stHeader"] { background-color: #0a1128; }
[data-testid="stSidebar"] { background-color: #0d1633; }
html, body, [class*="css"], .stMarkdown, p, label, span { color: #dbe4ff; }
h1, h2, h3, h4 { color: #ffffff !important; }
[data-testid="stMetric"] {
    background: #121c3d; border: 1px solid #22305f;
    border-radius: 10px; padding: 14px 18px;
}
[data-testid="stMetricLabel"] p { color: #8fa3d6 !important; }
[data-testid="stMetricValue"] { color: #ffffff; }
[data-testid="stFileUploader"] section { background: #121c3d; border: 1px dashed #3a4d8f; }
.stButton > button, .stDownloadButton > button {
    background: #121c3d; color: #ffffff; border: 1px solid #3a4d8f; border-radius: 8px;
}
.stButton > button p, .stDownloadButton > button p { color: inherit !important; }
.stButton > button:hover:not(:disabled) { border-color: #5bc0ff; color: #5bc0ff; }
.stButton > button:disabled { opacity: 0.4; }
.stButton > button[kind="primary"] { background: #1f6feb; border-color: #1f6feb; }
.sentinel-subtitle { color: #8fa3d6; margin-top: -10px; }
.status-pill {
    display: inline-block; padding: 6px 16px; border-radius: 999px;
    font-weight: 600; font-size: 0.85rem; border: 1px solid;
}
.status-standby    { color: #ffc857; border-color: #ffc857; background: rgba(255,200,87,0.10); }
.status-ready      { color: #3ddc97; border-color: #3ddc97; background: rgba(61,220,151,0.10); }
.status-processing { color: #5bc0ff; border-color: #5bc0ff; background: rgba(91,192,255,0.10); }
.status-error      { color: #ff5c7a; border-color: #ff5c7a; background: rgba(255,92,122,0.10); }
</style>
"""
