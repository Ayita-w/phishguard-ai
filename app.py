import re
from html import escape

import joblib
import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from phishguard_features import extract_features, FEATURE_NAMES
import redflags

st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def squash(s):
    """Collapse newlines/indentation so Markdown never treats the HTML as a code block."""
    return re.sub(r"\s*\n\s*", " ", s)


def show(s):
    st.markdown(squash(s), unsafe_allow_html=True)


# ------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------
show(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
:root {
    --surface: #111a33; --border: #1f2c4d; --text: #e6ebf5; --muted: #8b97b5;
    --accent: #2dd4bf; --blue: #60a5fa;
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp textarea {
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp {
    background-color: #0b1020;
    background-image:
        linear-gradient(rgba(45,212,191,0.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(45,212,191,0.045) 1px, transparent 1px),
        radial-gradient(1100px 520px at 8% -8%, rgba(45,212,191,0.16), transparent 60%),
        radial-gradient(900px 520px at 100% 0%, rgba(96,165,250,0.16), transparent 55%);
    background-size: 44px 44px, 44px 44px, auto, auto;
    color: var(--text);
}
.stApp p, .stApp li, .stApp label { color: var(--text); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1200px; }

/* animations */
@keyframes blink { 50% { opacity: 0.3; } }
@keyframes grow { from { width: 0; } }
@keyframes fadein { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: none; } }
@keyframes pulseRed {
    0%, 100% { box-shadow: 0 0 0 0 rgba(244,63,94,0.35); }
    50% { box-shadow: 0 0 30px 2px rgba(244,63,94,0.40); }
}
@keyframes glow {
    0%, 100% { box-shadow: 0 0 18px -4px rgba(45,212,191,0.55); }
    50% { box-shadow: 0 0 30px 0 rgba(96,165,250,0.60); }
}

/* hero */
.hero { display: flex; align-items: center; gap: 16px; }
.logo {
    width: 60px; height: 60px; border-radius: 16px; display: flex;
    align-items: center; justify-content: center; font-size: 31px;
    background: linear-gradient(135deg, rgba(45,212,191,0.25), rgba(96,165,250,0.25));
    border: 1px solid rgba(45,212,191,0.5); animation: glow 3s ease-in-out infinite;
}
.hero-title { font-size: 2.6rem; font-weight: 800; letter-spacing: -0.5px; line-height: 1.1; color: #ffffff; }
.hero-title span {
    background: linear-gradient(90deg, #2dd4bf, #60a5fa);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero-sub { color: var(--muted); font-size: 1rem; margin-top: 3px; }
.pills { display: flex; gap: 8px; flex-wrap: wrap; margin: 14px 0 6px 0; }
.pill {
    font-size: 0.75rem; padding: 4px 11px; border-radius: 999px;
    border: 1px solid var(--border); color: var(--muted); background: rgba(255,255,255,0.02);
}
.pill.live { color: #86efac; border-color: rgba(34,197,94,0.45); }
.dot {
    display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    background: #22c55e; margin-right: 6px; animation: blink 1.4s infinite;
}
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 10px 0 14px 0; }
.kpi {
    background: rgba(17,26,51,0.75); border: 1px solid var(--border);
    border-radius: 14px; padding: 12px 16px;
}
.kv { font-size: 1.5rem; font-weight: 700; color: var(--accent); }
.kl { font-size: 0.75rem; color: var(--muted); }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { height: 46px; padding: 0 16px; color: var(--muted); font-weight: 600; }
.stTabs [aria-selected="true"] { color: var(--accent) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); }

/* inputs */
.stTextArea textarea {
    background: #0d1530 !important; color: var(--text) !important;
    border: 1px solid var(--border) !important; border-radius: 12px !important;
    font-family: 'JetBrains Mono', monospace !important; font-size: 0.85rem !important;
}
.stTextArea textarea:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent) !important; }

/* buttons */
div[data-testid="stButton"], .stButton { width: 100%; }
.stButton > button {
    width: 100%; background: #0d1530; color: var(--text); border: 1px solid var(--border);
    border-radius: 10px; font-weight: 600; padding: 0.55rem 0.6rem; transition: all 0.15s ease;
}
.stButton > button p { color: inherit !important; white-space: nowrap; }
.stButton > button:hover { border-color: var(--accent); color: var(--accent); transform: translateY(-1px); }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #2dd4bf, #3b82f6); color: #04121f; border: none;
    font-weight: 700; padding: 0.7rem 1rem; font-size: 1rem;
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    filter: brightness(1.12); color: #04121f;
}

/* metrics / expander */
[data-testid="stMetric"] {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 14px 18px;
}
[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; }

/* cards */
.section { font-size: 1.05rem; font-weight: 700; color: #ffffff; margin: 8px 0 10px 0; }
.rcard {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 18px 20px; margin-bottom: 14px;
}
.kicker { font-size: 0.72rem; letter-spacing: 0.14em; color: var(--muted); text-transform: uppercase; font-weight: 600; }
.verdict { font-size: 1.5rem; font-weight: 800; margin: 4px 0 2px 0; }
.conf { color: var(--muted); font-size: 0.85rem; margin-bottom: 10px; }
.row { display: flex; justify-content: space-between; font-size: 0.85rem; color: var(--muted); margin-top: 8px; }
.track { background: #0d1530; border-radius: 999px; height: 8px; margin-top: 5px; overflow: hidden; }
.fill { height: 8px; border-radius: 999px; animation: grow 0.9s ease-out; }
.mono { font-family: 'JetBrains Mono', monospace; }
.idle-text { color: var(--muted); font-size: 0.95rem; margin-top: 8px; line-height: 1.6; }

/* threat banner */
.threat { border: 1px solid; border-left-width: 5px; border-radius: 16px; padding: 16px 20px; margin-bottom: 14px; }
.threat.crit { animation: pulseRed 1.8s infinite; }
.tlevel { font-size: 2rem; font-weight: 800; letter-spacing: 0.04em; }
.tmsg { color: var(--text); opacity: 0.85; font-size: 0.9rem; margin-top: 2px; }

/* gauges */
.duo { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.gauge { text-align: center; margin-bottom: 0; }
.gauge .row { text-align: left; }
.ring {
    width: 118px; height: 118px; border-radius: 50%; margin: 12px auto 8px auto;
    display: flex; align-items: center; justify-content: center;
}
.ring-in {
    width: 92px; height: 92px; border-radius: 50%; background: #111a33;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
}
.ring-in b { font-size: 1.5rem; color: #ffffff; }
.ring-in small { font-size: 0.65rem; color: var(--muted); }

/* idle layout helpers */
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 14px; }
.step {
    background: rgba(17,26,51,0.75); border: 1px dashed #2a3b66; border-radius: 14px;
    padding: 12px 14px; font-size: 0.82rem; color: var(--muted);
}
.step b { display: block; color: var(--accent); font-size: 1.1rem; margin-bottom: 2px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.grid4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.mini { border-left: 4px solid; margin-bottom: 0; padding: 14px 16px; }
.mini .verdict { font-size: 1.1rem; }
.mini .conf { margin-bottom: 0; font-size: 0.8rem; }

/* terminal */
.term {
    background: #060b17; border: 1px solid #16304a; border-radius: 12px; padding: 14px 16px;
    font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; line-height: 1.75; color: #9fb3c8;
}
.tl { opacity: 0; animation: fadein 0.45s forwards; }
.tl.cmd { color: #2dd4bf; }
.tl .ok { color: #22c55e; }
.tl .warn { color: #f59e0b; }
.tl .crit { color: #f43f5e; }

/* highlighted email */
.mailbox {
    background: #0b1226; border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
    max-height: 260px; overflow: auto; line-height: 1.8; font-size: 0.88rem; color: #c9d4ea;
}
.hl { background: rgba(244,63,94,0.18); color: #fda4af; border-radius: 4px; padding: 0 3px; }
.hl.url { background: rgba(251,146,60,0.18); color: #fdba74; text-decoration: underline; }

/* confusion matrix */
.cm { width: 100%; border-collapse: separate; border-spacing: 6px; margin-top: 10px; border: none !important; }
.cm th { background: transparent !important; border: none !important; font-size: 0.75rem; color: var(--muted); font-weight: 600; text-align: center; }
.cm td { border: none !important; text-align: center; border-radius: 10px; padding: 16px 0; font-size: 1.3rem; font-weight: 700; color: #ffffff; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.chip { font-size: 0.75rem; padding: 4px 10px; border-radius: 999px; border: 1px solid #27385f; color: #6b7a99; }
.chip.hit { color: #fda4af; border-color: rgba(244,63,94,0.5); background: rgba(244,63,94,0.10); }
</style>
"""
)

# ------------------------------------------------------------------
# Models (loaded once)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading AI models...")
def load_models():
    rf = joblib.load("authorship_rf.joblib")
    tok = AutoTokenizer.from_pretrained("distilbert_phishing_mixed")
    bert = AutoModelForSequenceClassification.from_pretrained("distilbert_phishing_mixed")
    bert.eval()
    return rf, tok, bert


rf_model, tokenizer, bert_model = load_models()


def analyze(text):
    clean = re.sub(r"\s+", " ", text).strip()

    # Module 1: authorship (0 = Human, 1 = AI)
    feats = pd.DataFrame([extract_features(clean)])[FEATURE_NAMES]
    author_probs = rf_model.predict_proba(feats)[0]

    # Module 2: phishing (0 = Safe, 1 = Phishing)
    enc = tokenizer(clean, truncation=True, max_length=256, return_tensors="pt")
    n_tokens = int(enc["input_ids"].shape[1])
    with torch.no_grad():
        phish_probs = torch.softmax(bert_model(**enc).logits, dim=1)[0].numpy()

    return clean, feats, author_probs, phish_probs, n_tokens


# ------------------------------------------------------------------
# UI helpers
# ------------------------------------------------------------------
THREAT = {
    (False, False): ("LOW", "#22c55e", "No threat found by the models (not a guarantee)."),
    (True, False): ("MEDIUM", "#f59e0b", "AI-generated, but no phishing intent detected."),
    (False, True): ("HIGH", "#fb923c", "Human-written phishing email."),
    (True, True): ("CRITICAL", "#f43f5e", "AI-generated phishing: polished text with malicious intent."),
}


def bars_html(rows):
    out = ""
    for label, p, c in rows:
        out += (
            f'<div class="row"><span>{label}</span><span class="mono">{p * 100:.1f}%</span></div>'
            f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%;background:{c}"></div></div>'
        )
    return out


def gauge_card(kicker, verdict, conf, color, rows):
    pct = conf * 100
    return (
        f'<div class="rcard gauge"><div class="kicker">{kicker}</div>'
        f'<div class="ring" style="background:conic-gradient({color} {pct:.1f}%, #18244a 0);'
        f'box-shadow:0 0 28px -8px {color}">'
        f'<div class="ring-in"><b class="mono">{pct:.0f}%</b><small>confidence</small></div></div>'
        f'<div class="verdict" style="color:{color}">{verdict}</div>{bars_html(rows)}</div>'
    )


def threat_banner(level, color, msg):
    extra = " crit" if level == "CRITICAL" else ""
    return (
        f'<div class="threat{extra}" style="border-color:{color};'
        f'background:linear-gradient(135deg,{color}22,transparent)">'
        f'<div class="kicker">Threat level</div>'
        f'<div class="tlevel" style="color:{color}">{level}</div>'
        f'<div class="tmsg">{msg}</div></div>'
    )


def matrix_html(cols):
    combos = [
        ("Human · Safe", (False, False)),
        ("AI · Safe", (True, False)),
        ("Human · Phishing", (False, True)),
        ("AI · Phishing", (True, True)),
    ]
    cards = ""
    for name, key in combos:
        level, color, msg = THREAT[key]
        cards += (
            f'<div class="rcard mini" style="border-left-color:{color}">'
            f'<div class="kicker">{name}</div>'
            f'<div class="verdict" style="color:{color}">{level}</div>'
            f'<div class="conf">{msg}</div></div>'
        )
    return f'<div class="grid{cols}">{cards}</div>'


def scan_log(n_words, n_links, n_tokens, a_probs, p_probs, level, is_ai, is_phish, n_rf=0):
    a_label = "AI-generated" if is_ai else "Human-written"
    p_label = "PHISHING" if is_phish else "SAFE"
    final_cls = {"LOW": "ok", "MEDIUM": "warn", "REVIEW": "warn", "HIGH": "warn", "CRITICAL": "crit"}[level]
    lines = [
        ("cmd", None, "$ phishguard --scan email.txt"),
        ("ok", "ok", f"cleaned text: {n_words} words, {n_links} link(s)"),
        ("ok", "ok", "stylometric features extracted (13)"),
        ("ok", "ok", f"random forest: {a_label} ({max(a_probs) * 100:.1f}%)"),
        ("ok", "ok", f"distilbert tokens: {n_tokens} (max 256)"),
        ("ok", "ok", f"transformer: {p_label} ({max(p_probs) * 100:.1f}%)"),
        ("warn" if n_rf else "ok", "!!" if n_rf else "ok", f"red-flag check: {n_rf} of {redflags.TOTAL} families"),
        (final_cls, "!!" if final_cls != "ok" else "ok", f"threat level: {level}"),
    ]
    out = ""
    for i, (cls, tag, text) in enumerate(lines):
        tag_html = f'<span class="{cls}">[{tag}]</span> ' if tag else ""
        out += f'<div class="tl {"cmd" if tag is None else ""}" style="animation-delay:{i * 0.35:.2f}s">{tag_html}{text}</div>'
    return f'<div class="term">{out}</div>'


def redflag_card(hits, color):
    n = len(hits)
    chips = ""
    for name in redflags.RULES:
        if name in hits:
            chips += f'<span class="chip hit">{name}: {escape(", ".join(hits[name][:2]))}</span>'
        else:
            chips += f'<span class="chip">{name}</span>'
    return (
        f'<div class="rcard" style="margin-top:14px"><div class="kicker">Module 3 · Red-flag check (rules)</div>'
        f'<div class="verdict" style="color:{color}">{n} of {redflags.TOTAL} red flags</div>'
        f'<div class="conf">Rule-based scan for social-engineering patterns. It works even when the AI models are unsure.</div>'
        f'<div class="chips">{chips}</div></div>'
    )


STEMS = [
    "wire transfer", "authori", "payment", "late fee", "portal", "gift card", "bitcoin",
    "within 24 hours", "limited time", "card number", "unauthori", "immediate", "password",
    "suspen", "confirm", "verif", "urgent", "click", "login", "claim", "winner", "expir", "bank", "ssn",
]
INDICATOR_RE = re.compile(
    r"(https?://[^\s<]+)|\b((?:" + "|".join(re.escape(s) for s in STEMS) + r")\w*)",
    re.IGNORECASE,
)


def highlight(text):
    count = 0

    def repl(m):
        nonlocal count
        count += 1
        if m.group(1):
            return f'<mark class="hl url">{m.group(1)}</mark>'
        return f'<mark class="hl">{m.group(2)}</mark>'

    return INDICATOR_RE.sub(repl, escape(text)), count


def cm_html(title, cm, labels):
    mx = max(max(r) for r in cm)
    body = ""
    for i, r in enumerate(cm):
        cells = ""
        for j, v in enumerate(r):
            rgb = "34,197,94" if i == j else "244,63,94"
            a = 0.10 + 0.6 * v / mx
            cells += f'<td style="background:rgba({rgb},{a:.2f})"><span class="mono">{v}</span></td>'
        body += f"<tr><th>Actual {labels[i]}</th>{cells}</tr>"
    head = "".join(f"<th>Predicted {l}</th>" for l in labels)
    return (
        f'<div class="rcard"><div class="kicker">{title}</div>'
        f'<table class="cm"><tr><th></th>{head}</tr>{body}</table></div>'
    )


SAMPLES = {
    "✅ Legit": (
        "Hi team, just a quick reminder that our weekly project meeting has moved to "
        "Thursday at 2 PM in the second floor conference room. Please bring your progress "
        "notes and the updated timeline for the lab report. If you can't make it, send me "
        "your update by email beforehand so we can include it in the discussion. Thanks, Ahmed"
    ),
    "🎣 Phishing": (
        "URGENT: Your bank account has been suspended! We detected unusual login attempts "
        "on your account. Verify your identity within 24 hours at "
        "http://secure-bank-verify.example.com/login or your account will be permanently "
        "closed. You must enter your username, password and card number to restore access "
        "immediately. Security Department"
    ),
    "🤖 AI phishing": (
        "Dear Michael, I hope this email finds you well. We have recently detected some "
        "unusual activity on your account and it is crucial that we address this matter "
        "promptly to protect your funds. To ensure the security of your account, please "
        "confirm your details by clicking [here](https://secure-account-check.example.com). "
        "Failure to do so within 24 hours may result in a temporary suspension. Thank you for "
        "your cooperation. Best regards, Laura Thompson, Head of Security"
    ),
}


def set_sample(name):
    st.session_state["email_text"] = SAMPLES[name]


# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
show(
    """
<div class="hero">
  <div class="logo">🛡️</div>
  <div>
    <div class="hero-title">PhishGuard <span>AI</span></div>
    <div class="hero-sub">Who wrote this email, and is it a threat?</div>
  </div>
</div>
<div class="pills">
  <span class="pill live"><i class="dot"></i>Models online</span>
  <span class="pill">DistilBERT</span><span class="pill">Stylometric analysis</span>
  <span class="pill">scikit-learn</span><span class="pill">Streamlit</span>
</div>
<div class="kpis">
  <div class="kpi"><div class="kv mono">17.5K</div><div class="kl">emails in phishing dataset</div></div>
  <div class="kpi"><div class="kv mono">0.978</div><div class="kl">phishing F1 (DistilBERT)</div></div>
  <div class="kpi"><div class="kv mono">0.994</div><div class="kl">authorship F1 (stylometric)</div></div>
  <div class="kpi"><div class="kv mono">0.983</div><div class="kl">F1 on AI-generated emails</div></div>
</div>
"""
)

tab_analyze, tab_perf, tab_about = st.tabs(["🔍 Analyze", "📊 Performance", "ℹ️ About"])

# ------------------------------------------------------------------
# Tab 1: Analyze
# ------------------------------------------------------------------
with tab_analyze:
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        show('<div class="section">📨 Email to analyze</div>')
        st.caption("Load a sample or paste your own email")
        sample_cols = st.columns(3, gap="small")
        for col, name in zip(sample_cols, SAMPLES):
            col.button(name, on_click=set_sample, args=(name,), key="s_" + name, use_container_width=True)

        email_text = st.text_area(
            "Email text",
            key="email_text",
            height=230,
            placeholder="Paste the email body here...",
            label_visibility="collapsed",
        )
        analyze_clicked = st.button("🔍  Analyze email", type="primary", key="analyze", use_container_width=True)

        if analyze_clicked:
            if not email_text.strip():
                st.session_state["result"] = None
                st.warning("Please paste an email first.")
            else:
                with st.spinner("Scanning email..."):
                    clean, feats, a_probs, p_probs, n_tokens = analyze(email_text)
                st.session_state["result"] = {
                    "raw": email_text,
                    "clean": clean,
                    "feats": feats,
                    "a": a_probs,
                    "p": p_probs,
                    "tokens": n_tokens,
                }

    res = st.session_state.get("result")
    has_result = bool(res) and res["raw"] == email_text

    with right:
        show('<div class="section">🛰️ Analysis</div>')
        if not has_result:
            show(
                """
<div class="rcard">
  <div class="kicker">Awaiting input</div>
  <div class="idle-text">Pick a sample or paste an email, then press <b>Analyze email</b>.
  Two independent models will tell you <b>who wrote it</b> (human or AI) and
  <b>what it is for</b> (safe or phishing).</div>
</div>
<div class="steps">
  <div class="step"><b>01</b>Paste an email</div>
  <div class="step"><b>02</b>Two models scan it</div>
  <div class="step"><b>03</b>Get a threat level</div>
</div>
<div class="kicker" style="margin-bottom:8px">Possible outcomes</div>
"""
            )
            show(matrix_html(2))
        else:
            a_probs, p_probs = res["a"], res["p"]
            is_ai = bool(a_probs[1] >= 0.5)
            is_phish = bool(p_probs[1] >= 0.5)
            n_words = len(res["clean"].split())
            n_links = len(re.findall(r"https?://\S+", res["clean"]))

            rf_hits = redflags.scan(res["clean"])
            n_rf = len(rf_hits)
            a_uncertain = max(a_probs) < 0.65
            level, tcolor, msg = THREAT[(is_ai, is_phish)]
            if a_uncertain:
                msg += " Authorship is uncertain (confidence below 65%)."
            if not is_phish and redflags.needs_review(rf_hits):
                level, tcolor = "REVIEW", "#fb923c"
                msg = (f"The models found no phishing, but the text matches {n_rf} of {redflags.TOTAL} "
                       "social-engineering red flags. Treat it with caution and verify the sender.")
            rf_color = "#f43f5e" if redflags.needs_review(rf_hits) else ("#f59e0b" if n_rf >= 2 else "#22c55e")
            show(threat_banner(level, tcolor, msg))
            show(
                '<div class="duo">'
                + gauge_card(
                    "Module 1 · Authorship",
                    ("Uncertain · leans " + ("AI" if is_ai else "human")) if a_uncertain
                    else ("AI-generated" if is_ai else "Human-written"),
                    max(a_probs),
                    "#94a3b8" if a_uncertain else ("#60a5fa" if is_ai else "#22c55e"),
                    [("Human", a_probs[0], "#22c55e"), ("AI", a_probs[1], "#60a5fa")],
                )
                + gauge_card(
                    "Module 2 · Intent",
                    "Phishing" if is_phish else "Safe",
                    max(p_probs),
                    "#f43f5e" if is_phish else "#22c55e",
                    [("Safe", p_probs[0], "#22c55e"), ("Phishing", p_probs[1], "#f43f5e")],
                )
                + "</div>"
            )
            show(redflag_card(rf_hits, rf_color))
            if n_words < 40:
                st.warning(
                    f"Only {n_words} words: the authorship model is less reliable on short "
                    "emails (it was trained on longer ones)."
                )

    if has_result:
        st.write("")
        log_col, mail_col = st.columns(2, gap="large")
        with log_col:
            show('<div class="section">🖥️ Scan log</div>')
            show(scan_log(n_words, n_links, res["tokens"], a_probs, p_probs, level, is_ai, is_phish, n_rf))
        with mail_col:
            marked, n_flags = highlight(res["clean"])
            show(f'<div class="section">🔎 Suspicious indicators <span class="pill">{n_flags} found</span></div>')
            show(f'<div class="mailbox">{marked}</div>')
            st.caption("Simple keyword and link scan, separate from the AI models. Legitimate emails can contain these too.")

        with st.expander("🔬 Why this authorship result? (stylometric features)"):
            st.write(
                "The authorship model does not read the words. It looks only at these 13 "
                "writing-style numbers extracted from the email."
            )
            importance = pd.Series(rf_model.feature_importances_, index=FEATURE_NAMES)
            table = pd.DataFrame(
                {
                    "Feature": FEATURE_NAMES,
                    "Value in this email": res["feats"].iloc[0].round(4).values,
                    "Model importance": importance.round(4).values,
                }
            ).sort_values("Model importance", ascending=False)
            st.dataframe(table, hide_index=True)
            st.caption("Model importance = how much the model relies on each feature overall.")
            st.bar_chart(importance.sort_values())

# ------------------------------------------------------------------
# Tab 2: Performance
# ------------------------------------------------------------------
with tab_perf:
    m1, m2, m3 = st.columns(3)
    m1.metric("Authorship F1 (Stylometric + RF)", "0.994")
    m2.metric("Phishing F1 (DistilBERT)", "0.978")
    m3.metric("Phishing F1 on AI emails", "0.983", delta="+0.290 vs original-data model")

    cols = ["Model", "Accuracy", "Precision", "Recall", "F1"]

    show('<div class="section">Module 1 · Authorship (human vs AI)</div>')
    st.caption("Test set: 639 emails (20% hold-out). Stylometric model also had 5-fold CV, mean F1 0.988.")
    st.dataframe(
        pd.DataFrame(
            [
                ["Majority-class baseline", 0.6260, 0.6260, 1.0000, 0.7700],
                ["TF-IDF + Logistic Regression", 0.9937, 0.9901, 1.0000, 0.9950],
                ["Stylometric + Random Forest (used in app)", 0.9922, 0.9950, 0.9925, 0.9937],
            ],
            columns=cols,
        ),
        hide_index=True,
    )

    show('<div class="section">Module 2 · Phishing detection (safe vs phishing)</div>')
    st.caption(
        "Test set: 3,503 emails (20% hold-out). Numbers come from separate runs; "
        "differences of about 0.001 between runs are normal."
    )
    st.dataframe(
        pd.DataFrame(
            [
                ["Majority-class baseline", 0.6269, 0.0000, 0.0000, 0.0000],
                ["TF-IDF + Logistic Regression", 0.9797, 0.9647, 0.9816, 0.9731],
                ["DistilBERT, original data only", 0.9832, 0.9771, 0.9778, 0.9774],
                ["DistilBERT, original + AI emails (used in app)", 0.9834, 0.9800, 0.9755, 0.9778],
            ],
            columns=cols,
        ),
        hide_index=True,
    )

    show('<div class="section">Phishing detection on AI-generated emails</div>')
    st.caption(
        "Separate AI test set of 999 emails the model never saw. "
        "Adding AI emails to training fixed the domain gap."
    )
    ai_chart = pd.DataFrame(
        {
            "Original data only": [0.5946, 0.5581, 0.9120, 0.6925],
            "Original + AI emails": [0.9830, 0.9919, 0.9740, 0.9828],
        },
        index=["Accuracy", "Precision", "Recall", "F1"],
    )
    st.bar_chart(ai_chart)

    show('<div class="section">Confusion matrices</div>')
    c1, c2 = st.columns(2)
    with c1:
        show(cm_html("Authorship · Stylometric + RF", [[237, 2], [3, 397]], ["Human", "AI"]))
    with c2:
        show(cm_html("Phishing · DistilBERT (original data only)", [[2166, 30], [29, 1278]], ["Safe", "Phishing"]))

# ------------------------------------------------------------------
# Tab 3: About
# ------------------------------------------------------------------
with tab_about:
    show('<div class="section">How it works</div>')
    st.write(
        "Every email goes through two independent models. **Module 1** extracts 13 stylometric "
        "features (sentence length, word length, punctuation, vocabulary richness and more) and a "
        "Random Forest decides whether it was written by a human or an AI. **Module 2** is a "
        "fine-tuned DistilBERT transformer that decides whether the email is safe or phishing. "
        "Because the two decisions are independent, an AI-written email is not automatically "
        "treated as phishing. **Module 3** is a rule-based check for seven social-engineering "
        "patterns (urgency, payment requests, impersonation and more). It can raise a REVIEW "
        "warning even when the models say safe, which helps with emails the models have not "
        "seen before, such as CEO-fraud messages."
    )

    show('<div class="section">Threat matrix</div>')
    show(matrix_html(4))

    show('<div class="section">Data</div>')
    st.write(
        "- **Authorship dataset:** 3,191 unique emails (1,193 human, 1,998 AI-generated) after cleaning.\n"
        "- **Phishing dataset:** 17,514 unique emails (10,977 safe, 6,537 phishing) after cleaning.\n"
        "- Duplicates and empty emails were removed, whitespace was normalised, and all test sets "
        "were held out before training."
    )

    show('<div class="section">Limitations</div>')
    st.write(
        "- Human and AI emails come from different sources, so authorship accuracy may be lower on "
        "emails from other sources.\n"
        "- The authorship model is unreliable on very short emails.\n"
        "- AI emails were produced by one generator, so the AI test score may be optimistic.\n"
        "- AI-written \"legitimate\" emails often contain links and calls to action, which makes "
        "that benchmark ambiguous.\n"
        "- The suspicious-indicator highlighting and the red-flag check are simple keyword rules. "
        "They were only sanity-checked on a small hand-made set, so they can flag urgent legitimate "
        "emails and miss subtle phishing.\n"
        "- This is an academic project, not a production security tool."
    )

st.caption("PhishGuard AI · semester project · Python, scikit-learn, Hugging Face Transformers, Streamlit")