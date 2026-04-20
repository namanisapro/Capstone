import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import requests
from ui.api_client import ask, ask_agent, get_stats, get_history, clear_history, get_health


# ── Helpers ───────────────────────────────────────────────────────────────────

def _md(text: str) -> str:
    """Escape dollar signs so Streamlit doesn't render them as LaTeX."""
    return text.replace("$", r"\$")


# ── Constants ─────────────────────────────────────────────────────────────────

_AGENT_LABELS = {
    "rag_agent":            "RAG",
    "sql_agent":            "SQL",
    "comparison_agent":     "Compare",
    "trend_agent":          "Trend",
    "recommendation_agent": "Recommend",
}

_AGENT_DESCRIPTIONS = {
    "rag_agent":            "Searches customer reviews for opinions, sentiment & pros/cons.",
    "sql_agent":            "Queries the database for stats, counts, ratings & product listings.",
    "comparison_agent":     "Compares two or more products side-by-side.",
    "trend_agent":          "Analyzes how ratings or review volumes changed over time.",
    "recommendation_agent": "Recommends the best products based on price, category or use case.",
}

_SMART_EXAMPLES = [
    "What do customers say about noise-cancelling headphones?",
    "Best laptops under $1000",
    "How have phone ratings changed from 2020 to 2023?",
    "How many reviews are in the Electronics category?",
]

_DIRECT_EXAMPLES = {
    "rag":      ["What do customers say about wireless earbuds?",
                 "Pros and cons of mechanical keyboards"],
    "sql":      ["How many verified reviews are in Electronics?",
                 "What is the average rating for laptops?"],
    "compare":  ["Compare Sony WH-1000XM5 vs Bose QuietComfort 45",
                 "Compare iPad vs Samsung Galaxy Tab"],
    "trend":    ["How have laptop ratings changed from 2020 to 2023?",
                 "Show review volume trend for smartphones"],
    "recommend":["Best Bluetooth speakers under $50",
                 "Top rated cameras for beginners"],
}

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ShopSense AI",
    page_icon=None,
    layout="wide",
)

# ── Global CSS — green & black theme ─────────────────────────────────────────

st.markdown(
    """
    <style>
        /* ── Base ── */
        html, body, [data-testid="stAppViewContainer"] {
            background-color: #0d1117;
            color: #e6edf3;
        }
        .stApp { background-color: #0d1117; }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background-color: #111820;
            border-right: 1px solid #1f2d1f;
        }
        [data-testid="stSidebar"] * { color: #e6edf3 !important; }

        /* ── Primary button (Ask) ── */
        .stButton > button[kind="primary"] {
            background-color: #22c55e;
            color: #000;
            border: none;
            font-weight: 700;
            border-radius: 6px;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #16a34a;
            color: #fff;
        }

        /* ── Secondary / chip buttons ── */
        .stButton > button:not([kind="primary"]) {
            background-color: #161b22;
            color: #e6edf3;
            border: 1px solid #30363d;
            border-radius: 6px;
            font-size: 0.82rem;
        }
        .stButton > button:not([kind="primary"]):hover {
            border-color: #22c55e;
            color: #22c55e;
        }

        /* ── Text inputs ── */
        .stTextArea textarea,
        .stTextInput input {
            background-color: #161b22 !important;
            color: #e6edf3 !important;
            border: 1px solid #30363d !important;
            border-radius: 6px !important;
        }
        .stTextArea textarea:focus,
        .stTextInput input:focus {
            border-color: #22c55e !important;
            box-shadow: 0 0 0 2px #22c55e33 !important;
        }

        /* ── Metrics ── */
        [data-testid="stMetric"] {
            background-color: #161b22;
            border: 1px solid #1a3a1a;
            border-radius: 8px;
            padding: 0.6rem 0.8rem;
        }
        [data-testid="stMetricValue"] { color: #22c55e !important; font-weight: 700; }
        [data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 0.78rem; }

        /* ── Tabs ── */
        .stTabs [data-baseweb="tab-list"] {
            background-color: #0d1117;
            border-bottom: 1px solid #30363d;
        }
        .stTabs [data-baseweb="tab"] {
            color: #8b949e;
            background-color: transparent;
        }
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            color: #22c55e;
            border-bottom: 2px solid #22c55e;
        }
        .stTabs [data-baseweb="tab"]:hover { color: #e6edf3; }

        /* ── Expander ── */
        .streamlit-expanderHeader {
            background-color: #161b22 !important;
            color: #e6edf3 !important;
            border: 1px solid #30363d;
            border-radius: 6px;
        }
        .streamlit-expanderContent {
            background-color: #161b22 !important;
            border: 1px solid #30363d;
            border-top: none;
        }

        /* ── Divider ── */
        hr { border-color: #1f2d1f !important; }

        /* ── Captions & small text ── */
        .stCaption, small, .st-emotion-cache-16idsys p {
            color: #6e7681 !important;
        }

        /* ── Spinner ── */
        .stSpinner > div { border-top-color: #22c55e !important; }

        /* ── Warning / error banners ── */
        [data-testid="stAlert"] { border-radius: 8px; }

        /* ── Scrollbar ── */
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: #0d1117; }
        ::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }
        ::-webkit-scrollbar-thumb:hover { background: #22c55e; }

        /* ── Hero tagline ── */
        .hero-tagline {
            font-size: 1.05rem;
            color: #6e7681;
            margin-top: -0.4rem;
            margin-bottom: 1.2rem;
            letter-spacing: 0.01em;
        }
        .hero-tagline span {
            color: #22c55e;
            font-weight: 600;
        }

        /* ── Answer card ── */
        .answer-card {
            background: #0d2818;
            border-left: 4px solid #22c55e;
            border-radius: 8px;
            padding: 1.2rem 1.5rem;
            margin-top: 0.5rem;
            color: #e6edf3;
            line-height: 1.7;
        }

        /* ── Agent badge ── */
        .agent-badge {
            display: inline-block;
            background: #1a3a1a;
            color: #22c55e;
            border: 1px solid #22c55e44;
            border-radius: 4px;
            padding: 0.1rem 0.5rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 4px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Component helpers ─────────────────────────────────────────────────────────

def show_agent_flow(agents_called: list[str]):
    """Animate the agent routing chain step by step."""
    if not agents_called:
        return

    st.markdown("### Agent Workflow")
    placeholder = st.empty()
    nodes = (
        [":green[Supervisor]"]
        + [f":orange[{_AGENT_LABELS.get(a, a)}]" for a in agents_called]
        + [":green[END]"]
    )

    for i in range(1, len(nodes) + 1):
        parts = []
        for j, node in enumerate(nodes):
            if j < i:
                parts.append(f"**{node}**")
            else:
                parts.append(f":gray[{node.split('[')[-1].rstrip(']')}]")
        placeholder.markdown("## " + "  →  ".join(parts))
        time.sleep(0.5)
    st.markdown("")


def answer_card(answer: str, time_taken: float):
    """Render the LLM answer inside a styled green-bordered card."""
    st.markdown(
        '<div class="answer-card">',
        unsafe_allow_html=True,
    )
    st.markdown(_md(answer))
    st.markdown("</div>", unsafe_allow_html=True)
    st.caption(f"{time_taken}s")


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ShopSense AI")
    st.markdown(
        '<p class="hero-tagline">Multi-agent <span>Amazon review intelligence</span></p>',
        unsafe_allow_html=True,
    )

    # API health
    health = get_health()
    dot    = "[ok]" if health["status"] == "ok" else "[down]"
    st.markdown(
        f"{dot} API: **{health['status']}** &nbsp;|&nbsp; "
        f"DB: {health['db']} &nbsp;|&nbsp; Chroma: {health['chroma']}"
    )

    st.divider()

    # Dataset stats
    stats = get_stats()
    if stats:
        st.subheader("Dataset")
        col1, col2 = st.columns(2)
        col1.metric("Reviews",    f"{stats['total_reviews']:,}")
        col2.metric("Products",   f"{stats['total_products']:,}")
        col1.metric("Categories", stats["total_categories"])
        col2.metric(
            "Date Range",
            f"{stats['date_range_start'][:4]}–{stats['date_range_end'][:4]}",
        )

    st.divider()

    # Agent directory
    st.subheader("Agents")
    for agent_id, desc in _AGENT_DESCRIPTIONS.items():
        label = _AGENT_LABELS[agent_id]
        st.markdown(
            f'<span class="agent-badge">{label}</span> <small>{desc}</small>',
            unsafe_allow_html=True,
        )
        st.markdown("")   # spacing

    st.divider()

    # Recent query history
    st.subheader("Recent Queries")
    history = get_history()
    if history:
        for entry in history[:10]:
            agents_label = " → ".join(
                _AGENT_LABELS.get(a, a) for a in entry["agents_called"]
            ) or "guardrail"
            title = (
                entry["query"][:45] + "…"
                if len(entry["query"]) > 45
                else entry["query"]
            )
            with st.expander(title):
                preview = (
                    entry["answer"][:250] + "…"
                    if len(entry["answer"]) > 250
                    else entry["answer"]
                )
                st.markdown(_md(preview))
                st.caption(
                    f":green[{agents_label}] | {entry['timestamp'][:16]}"
                )
        if st.button("Clear History", use_container_width=True):
            clear_history()
            st.rerun()
    else:
        st.caption("No queries yet.")


# ── Main area ─────────────────────────────────────────────────────────────────

# Hero header
st.markdown("# ShopSense AI")
st.markdown(
    '<p class="hero-tagline">'
    'Turn millions of Amazon reviews into <span>instant insights</span> — '
    'powered by a multi-agent AI pipeline.'
    "</p>",
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(["Smart Ask", "Direct Agents"])


# ── Tab 1: Smart Ask ──────────────────────────────────────────────────────────

with tab1:
    st.header("Ask ShopSense AI")
    st.caption(
        "The supervisor automatically routes your question to the right agent(s). "
        "Just ask naturally."
    )

    # Example chips
    st.markdown("**Try an example:**")
    cols = st.columns(len(_SMART_EXAMPLES))
    for col, example in zip(cols, _SMART_EXAMPLES):
        chip_label = example[:35] + "…" if len(example) > 35 else example
        if col.button(chip_label, key=f"ex_{example[:20]}"):
            st.session_state["smart_query"] = example

    query = st.text_area(
        "Your question",
        placeholder="e.g. What do customers say about Sony noise-cancelling headphones?",
        height=80,
        key="smart_query",
    )

    if st.button("Ask", type="primary", key="smart_ask"):
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Routing to agents…"):
                try:
                    result = ask(query)

                    if not result.get("guardrail_passed", True):
                        st.warning(result["answer"])
                    else:
                        show_agent_flow(result["agents_called"])
                        answer_card(result["answer"], result["time_taken"])

                except requests.exceptions.ConnectionError:
                    st.error(
                        "Cannot reach the API. "
                        "Make sure the FastAPI server is running on port 8001."
                    )
                except Exception as e:
                    st.error(f"Error: {e}")


# ── Tab 2: Direct Agents ──────────────────────────────────────────────────────

with tab2:
    st.header("Direct Agent Query")
    st.caption("Bypass the supervisor and call a specific agent directly.")

    agent_tabs = st.tabs(["RAG", "SQL", "Compare", "Trend", "Recommend"])

    agents = [
        ("rag",       "RAG Agent",        "rag_agent"),
        ("sql",       "SQL Agent",        "sql_agent"),
        ("compare",   "Comparison Agent", "comparison_agent"),
        ("trend",     "Trend Agent",      "trend_agent"),
        ("recommend", "Recommend Agent",  "recommendation_agent"),
    ]

    for i, (agent_key, agent_label, agent_id) in enumerate(agents):
        with agent_tabs[i]:
            st.subheader(agent_label)
            st.caption(_AGENT_DESCRIPTIONS[agent_id])

            # Example chips
            st.markdown("**Try an example:**")
            ex_cols = st.columns(2)
            for col, ex in zip(ex_cols, _DIRECT_EXAMPLES[agent_key]):
                chip_label = ex[:40] + "…" if len(ex) > 40 else ex
                if col.button(chip_label, key=f"dex_{agent_key}_{ex[:15]}"):
                    st.session_state[f"direct_{agent_key}"] = ex

            q = st.text_area(
                "Query",
                placeholder=_DIRECT_EXAMPLES[agent_key][0],
                height=80,
                key=f"direct_{agent_key}",
            )

            if st.button("Ask", type="primary", key=f"btn_{agent_key}"):
                if not q.strip():
                    st.warning("Please enter a question.")
                else:
                    with st.spinner(f"Calling {agent_label}…"):
                        try:
                            result = ask_agent(agent_key, q)
                            show_agent_flow([agent_id])
                            answer_card(result["answer"], result["time_taken"])
                        except Exception as e:
                            err = str(e)
                            if "400" in err:
                                st.warning(f"Guardrail blocked: {err}")
                            else:
                                st.error(f"Error: {e}")
