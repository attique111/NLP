import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import time

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="NLP Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# CUSTOM CSS — Sharp Sci-Fi Terminal Aesthetic
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, .stApp {
    background-color: #05080F !important;
    font-family: 'Syne', sans-serif;
    color: #E2E8F0;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem !important; max-width: 1100px !important; margin: auto; }

/* ── Animated Grid Background ── */
.stApp::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(0,200,150,0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,200,150,0.04) 1px, transparent 1px);
    background-size: 44px 44px;
    pointer-events: none;
    z-index: 0;
    animation: gridDrift 20s linear infinite;
}
@keyframes gridDrift {
    from { background-position: 0 0; }
    to   { background-position: 44px 44px; }
}

/* ── Header ── */
.hero-wrap {
    text-align: center;
    padding: 3.5rem 0 2.5rem;
    position: relative;
}
.hero-label {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 4px;
    color: #00C896;
    text-transform: uppercase;
    border: 1px solid rgba(0,200,150,0.3);
    padding: 5px 16px;
    border-radius: 100px;
    margin-bottom: 20px;
    background: rgba(0,200,150,0.05);
}
.hero-title {
    font-size: clamp(36px, 6vw, 72px);
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -2px;
    line-height: 1.05;
    margin-bottom: 14px;
}
.hero-title span {
    color: #00C896;
    position: relative;
}
.hero-title span::after {
    content: '';
    position: absolute;
    bottom: 4px;
    left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #00C896, transparent);
    border-radius: 2px;
}
.hero-sub {
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    color: #5A7080;
    letter-spacing: 1px;
}

/* ── Stat Cards ── */
.stat-row {
    display: flex;
    gap: 16px;
    margin: 32px 0 28px;
    justify-content: center;
}
.stat-card {
    flex: 1;
    max-width: 220px;
    background: #0B1220;
    border: 1px solid #1A2535;
    border-top: 2px solid #00C896;
    border-radius: 10px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}
.stat-card:hover { transform: translateY(-3px); border-color: #00C896; }
.stat-num {
    font-family: 'Space Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: #00C896;
    display: block;
}
.stat-lbl {
    font-size: 11px;
    letter-spacing: 2px;
    color: #4A5568;
    text-transform: uppercase;
    margin-top: 4px;
}

/* ── Search Box ── */
.search-wrap {
    background: #0B1220;
    border: 1px solid #1A2535;
    border-radius: 14px;
    padding: 28px 32px;
    margin-bottom: 28px;
}
.search-wrap label {
    font-family: 'Space Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 2px !important;
    color: #4A8A6F !important;
    text-transform: uppercase !important;
    margin-bottom: 10px !important;
}
.stTextInput > div > div > input {
    background: #060D18 !important;
    border: 1px solid #1E3040 !important;
    border-radius: 8px !important;
    color: #E2E8F0 !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 15px !important;
    padding: 14px 18px !important;
    transition: border-color 0.2s !important;
}
.stTextInput > div > div > input:focus {
    border-color: #00C896 !important;
    box-shadow: 0 0 0 3px rgba(0,200,150,0.12) !important;
}
.stTextInput > div > div > input::placeholder { color: #2D4055 !important; }

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #00C896 0%, #009E78 100%) !important;
    color: #05080F !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 13px !important;
    font-weight: 700 !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 14px 36px !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: opacity 0.2s, transform 0.15s !important;
}
.stButton > button:hover {
    opacity: 0.88 !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── Section Headers ── */
.sec-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 36px 0 18px;
}
.sec-header-line {
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, #1A2535, transparent);
}
.sec-header-text {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 3px;
    color: #4A8A6F;
    text-transform: uppercase;
    white-space: nowrap;
}

/* ── Best Match Card ── */
.best-card {
    background: linear-gradient(135deg, #071A12 0%, #0A1F18 100%);
    border: 1px solid #155740;
    border-left: 4px solid #00C896;
    border-radius: 12px;
    padding: 26px 28px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.best-card::before {
    content: 'BEST MATCH';
    position: absolute;
    top: 16px; right: 18px;
    font-family: 'Space Mono', monospace;
    font-size: 9px;
    letter-spacing: 3px;
    color: #00C896;
    opacity: 0.6;
}
.best-card::after {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 120px; height: 120px;
    background: radial-gradient(circle, rgba(0,200,150,0.08) 0%, transparent 70%);
    border-radius: 50%;
}
.best-doc-id {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 2px;
    color: #00C896;
    margin-bottom: 8px;
    opacity: 0.8;
}
.best-content {
    font-size: 18px;
    font-weight: 600;
    color: #FFFFFF;
    line-height: 1.5;
    margin-bottom: 16px;
}
.best-score {
    font-family: 'Space Mono', monospace;
    font-size: 32px;
    font-weight: 700;
    color: #00C896;
    display: block;
}
.best-score-lbl {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    color: #2D6E55;
    text-transform: uppercase;
}

/* ── Result Cards ── */
.result-card {
    background: #0B1220;
    border: 1px solid #1A2535;
    border-radius: 10px;
    padding: 20px 22px;
    margin-bottom: 10px;
    transition: border-color 0.2s, transform 0.15s;
    position: relative;
}
.result-card:hover {
    border-color: #2A4A6A;
    transform: translateX(4px);
}
.result-rank {
    position: absolute;
    top: 20px; right: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 1px;
    color: #1E3040;
}
.result-id {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    color: #3A7A5A;
    margin-bottom: 6px;
}
.result-text {
    font-size: 15px;
    color: #B0BEC5;
    line-height: 1.55;
    margin-bottom: 14px;
}
.result-score {
    font-family: 'Space Mono', monospace;
    font-size: 14px;
    font-weight: 700;
    color: #00C896;
}
.result-score-zero {
    font-family: 'Space Mono', monospace;
    font-size: 14px;
    color: #2D3748;
}

/* ── Progress Bar Override ── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #00C896, #00E8B0) !important;
    border-radius: 4px !important;
}
.stProgress > div > div > div {
    background: #0F1C2A !important;
    border-radius: 4px !important;
    height: 6px !important;
}

/* ── Divider ── */
hr { border-color: #0F1C2A !important; margin: 28px 0 !important; }

/* ── Footer ── */
.footer {
    text-align: center;
    padding: 48px 0 24px;
    border-top: 1px solid #0F1C2A;
    margin-top: 60px;
}
.footer-text {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 2px;
    color: #1E2D3A;
    text-transform: uppercase;
}
.footer-stack {
    margin-top: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    color: #00C896;
    opacity: 0.4;
    letter-spacing: 3px;
}

/* ── Metric Override ── */
[data-testid="stMetricValue"] {
    font-family: 'Space Mono', monospace !important;
    color: #00C896 !important;
    font-size: 24px !important;
}
[data-testid="stMetricLabel"] {
    font-family: 'Space Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 2px !important;
    color: #2D4055 !important;
    text-transform: uppercase !important;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# DOCUMENTS
# =====================================================

documents = [
    "Natural language processing helps computers understand human language",
    "Machine learning improves search engine performance and ranking",
    "TF IDF is widely used in information retrieval systems",
    "Search engines use cosine similarity to rank documents",
    "Text classification is a common task in natural language processing",
    "Artificial intelligence is transforming modern technology",
    "Chatbots use NLP techniques to communicate with users",
    "Deep learning models can analyze large amounts of text data",
    "Information retrieval systems help users find relevant documents",
    "Search engines process user queries and display relevant results"
]

titles = [f"DOC-{str(i+1).zfill(2)}" for i in range(len(documents))]


# =====================================================
# PRE-COMPUTE TF-IDF (cached for speed)
# =====================================================

@st.cache_resource
def build_index(docs):
    vec = TfidfVectorizer(stop_words='english')
    mat = vec.fit_transform(docs)
    return vec, mat

vectorizer, tfidf_matrix = build_index(documents)


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero-wrap">
    <div class="hero-label">⬡ Natural Language Processing</div>
    <h1 class="hero-title">Mini NLP <span>Search Engine</span></h1>
    <p class="hero-sub">TF-IDF · Cosine Similarity · Information Retrieval</p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# STATS ROW
# =====================================================

st.markdown("""
<div class="stat-row">
    <div class="stat-card">
        <span class="stat-num">10</span>
        <span class="stat-lbl">Documents</span>
    </div>
    <div class="stat-card">
        <span class="stat-num">TF-IDF</span>
        <span class="stat-lbl">Algorithm</span>
    </div>
    <div class="stat-card">
        <span class="stat-num">Cosine</span>
        <span class="stat-lbl">Similarity</span>
    </div>
    <div class="stat-card">
        <span class="stat-num">Sklearn</span>
        <span class="stat-lbl">Library</span>
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================
# SEARCH INPUT
# =====================================================

st.markdown('<div class="search-wrap">', unsafe_allow_html=True)

col_input, col_btn = st.columns([5, 1])

with col_input:
    query = st.text_input(
        "SEARCH QUERY",
        placeholder="e.g. NLP techniques, cosine similarity, deep learning...",
        label_visibility="visible"
    )

with col_btn:
    st.markdown("<div style='margin-top:28px'></div>", unsafe_allow_html=True)
    search_button = st.button("⟶  Search")

st.markdown('</div>', unsafe_allow_html=True)


# =====================================================
# SEARCH LOGIC
# =====================================================

if search_button and query.strip():
    start = time.time()

    query_vector = vectorizer.transform([query.strip()])
    scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    elapsed = (time.time() - start) * 1000  # ms

    results = pd.DataFrame({
        "id": titles,
        "content": documents,
        "score": scores
    }).sort_values("score", ascending=False).reset_index(drop=True)

    best = results.iloc[0]
    score_pct = f"{best['score']:.4f}"

    # ── Best Match ──────────────────────────────────
    st.markdown("""
    <div class="sec-header">
        <span class="sec-header-text">🎯 Best Match</span>
        <div class="sec-header-line"></div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="best-card">
        <div class="best-doc-id">▸ {best['id']}</div>
        <div class="best-content">{best['content']}</div>
        <span class="best-score">{score_pct}</span>
        <span class="best-score-lbl">Cosine Similarity Score</span>
    </div>
    """, unsafe_allow_html=True)

    # ── Timing Badge ────────────────────────────────
    st.markdown(f"""
    <p style="font-family:'Space Mono',monospace; font-size:11px;
              color:#2D6E55; letter-spacing:2px; margin-bottom:4px;">
        ⚡ Query processed in {elapsed:.2f} ms &nbsp;·&nbsp; {len(documents)} docs ranked
    </p>""", unsafe_allow_html=True)

    # ── Ranked Results ──────────────────────────────
    st.markdown("""
    <div class="sec-header">
        <span class="sec-header-text">📄 All Results — Ranked</span>
        <div class="sec-header-line"></div>
    </div>""", unsafe_allow_html=True)

    for rank, row in results.iterrows():
        score_class = "result-score" if row['score'] > 0 else "result-score-zero"
        score_str   = f"{row['score']:.4f}" if row['score'] > 0 else "0.0000 — no match"
        bar_val     = float(row['score'])

        st.markdown(f"""
        <div class="result-card">
            <div class="result-rank">#{rank+1}</div>
            <div class="result-id">▸ {row['id']}</div>
            <div class="result-text">{row['content']}</div>
            <span class="{score_class}">{score_str}</span>
        </div>
        """, unsafe_allow_html=True)
        st.progress(bar_val)

elif search_button and not query.strip():
    st.warning("Please enter a search query.")


# =====================================================
# HOW IT WORKS — Collapsible
# =====================================================

with st.expander("⬡  How does this work?"):
    st.markdown("""
    <div style="font-family:'Space Mono',monospace; font-size:13px;
                color:#5A8A7A; line-height:1.9; padding:8px 0;">

    <b style="color:#00C896">① TF-IDF Vectorization</b><br>
    Each document is converted into a numerical vector.
    TF (Term Frequency) measures how often a word appears in a document.
    IDF (Inverse Document Frequency) down-weights words common across all documents.
    <br><br>

    <b style="color:#00C896">② Query Transformation</b><br>
    The user's query is transformed using the same vocabulary
    learned during indexing — producing a query vector.
    <br><br>

    <b style="color:#00C896">③ Cosine Similarity</b><br>
    The angle between the query vector and each document vector is computed.
    A score of 1.0 = perfect match. 0.0 = no shared terms.
    Documents are ranked highest to lowest.

    </div>
    """, unsafe_allow_html=True)


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <p class="footer-text">Mini NLP Search Engine · Assignment Project</p>
    <p class="footer-stack">Python · Streamlit · Scikit-learn · Pandas</p>
</div>
""", unsafe_allow_html=True)