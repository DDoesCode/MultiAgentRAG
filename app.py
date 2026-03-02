import pathfinder  # noqa

import streamlit as st
import tempfile, os
from pathlib import Path

# -------------------------------------------------------
# Page Config
# -------------------------------------------------------
st.set_page_config(
    page_title="Enterprise Document Intelligence",
    layout="wide",
)

# -------------------------------------------------------
# GLOBAL CSS + NAVBAR
# -------------------------------------------------------
st.markdown("""
<style>

/* Remove top padding */
.block-container {
    padding-top: 0rem;
}

/* Hide Streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* NAVBAR */
.navbar {
    position: fixed;
    top: 0;
    width: 100%;
    background-color: white;
    border-bottom: 1px solid #E5E7EB;
    z-index: 9999;
    padding: 18px 60px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.nav-links {
    display: flex;
    gap: 30px;
}

.nav-links a {
    text-decoration: none;
    color: #4B5563;
    font-weight: 500;
    font-size: 14px;
    cursor: pointer;
}

.nav-links a.active {
    color: #DC2626;
    font-weight: 600;
}

/* Sections */
.section {
    padding: 140px 60px;
}

.anchor {
    scroll-margin-top: 120px;
}

/* Hero */
.hero {
    background: linear-gradient(90deg, #111827, #1F2937);
    color: white;
    border-radius: 8px;
}

/* Feature cards */
.feature-card {
    padding: 30px;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    background-color: #FFFFFF;
}

/* Buttons */
.stButton>button {
    background-color: #DC2626;
    color: white;
    border-radius: 4px;
    padding: 0.6em 1.4em;
    font-weight: 500;
    border: none;
}

.stButton>button:hover {
    background-color: #B91C1C;
}

</style>

<div class="navbar">
    <div style="font-weight:600; font-size:18px;">
        Enterprise AI Platform
    </div>
    <div class="nav-links">
        <a onclick="scrollToSection('hero')" id="link-hero">Overview</a>
        <a onclick="scrollToSection('features')" id="link-features">Capabilities</a>
        <a onclick="scrollToSection('platform')" id="link-platform">Platform</a>
        <a onclick="scrollToSection('metrics')" id="link-metrics">Metrics</a>
    </div>
</div>

<script>
function scrollToSection(id) {
    document.getElementById(id).scrollIntoView({behavior: 'smooth'});
}

const sections = ['hero','features','platform','metrics'];

window.addEventListener('DOMContentLoaded', () => {
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                sections.forEach(id => {
                    document.getElementById('link-'+id).classList.remove('active');
                });
                document.getElementById('link-'+entry.target.id).classList.add('active');
            }
        });
    }, { threshold: 0.6 });

    sections.forEach(id => {
        const el = document.getElementById(id);
        if (el) observer.observe(el);
    });
});
</script>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# HERO
# -------------------------------------------------------
st.markdown("""
<div id="hero" class="section hero anchor">
    <h1 style="font-size:42px; font-weight:600;">
        Enterprise Document Intelligence Platform
    </h1>
    <p style="font-size:18px; color:#D1D5DB; max-width:800px;">
        Retrieval-driven knowledge architecture designed for enterprise-scale
        semantic indexing and contextual AI synthesis.
    </p>
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# FEATURES
# -------------------------------------------------------
st.markdown("""
<div id="features" class="section anchor">
    <h2>Core Capabilities</h2>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h3>Document Ingestion</h3>
        <p>Automated parsing and normalization of enterprise documents.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h3>Semantic Retrieval</h3>
        <p>High-performance similarity search across vectorized content.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <h3>LLM Synthesis</h3>
        <p>Context-grounded response generation for knowledge workflows.</p>
    </div>
    """, unsafe_allow_html=True)

# -------------------------------------------------------
# PLATFORM INTERFACE
# -------------------------------------------------------
st.markdown("""
<div id="platform" class="section anchor">
    <h2>Platform Interface</h2>
</div>
""", unsafe_allow_html=True)

chosen_model = os.environ.get("OLLAMA_MODEL", "mistral")

tab_index, tab_query, tab_stats = st.tabs(
    ["Document Indexing", "Knowledge Query", "System Metrics"]
)

# INDEX TAB
with tab_index:

    uploaded = st.file_uploader(
        "Upload Documents",
        accept_multiple_files=True
    )

    if st.button("Run Indexing", disabled=not uploaded):
        from main import MultiAgentRAGOrchestrator
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for uf in uploaded:
                fp = Path(tmp) / uf.name
                fp.write_bytes(uf.getvalue())
                paths.append(str(fp))

            with st.spinner("Processing documents..."):
                rag = MultiAgentRAGOrchestrator(llm_model=chosen_model)
                result = rag.index_documents(paths)

        if not result.get("error"):
            st.success("Indexing completed successfully.")
            st.session_state["indexed"] = True

# QUERY TAB
with tab_query:

    query = st.text_area("Enter Query")

    if st.button("Execute Query", disabled=not query):
        from main import MultiAgentRAGOrchestrator
        rag = MultiAgentRAGOrchestrator(llm_model=chosen_model)

        with st.spinner("Generating response..."):
            result = rag.query(query)

        if not result.get("error"):
            st.subheader("Response")
            st.markdown(result["answer"])

# METRICS TAB
with tab_stats:

    if st.button("Refresh Metrics"):
        from embedding_agent import EmbeddingAgent
        stats = EmbeddingAgent().stats()

        st.metric("Total Chunks", stats["total_chunks"])
        st.metric("Collection", stats["collection"])