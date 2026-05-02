"""
app.py — Genome Sequence Alignment Visualiser
=============================================
Streamlit web application for interactive pairwise sequence alignment.

Tabs:
  🔬 Alignment           — run & display alignment results + complexity
  📊 Matrix Visualisation — interactive DP heatmap with traceback overlay
  ⚡ Algorithm Comparison — Compare All benchmark with Plotly bar charts

Run:
  streamlit run app.py
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import tracemalloc

from logic import (
    ScoringEngine,
    NeedlemanWunsch,
    SmithWaterman,
    Hirschberg,
    SeedAndExtend,
    AlignmentResult,
)
from utils import (
    parse_fasta,
    parse_fasta_file,
    validate_sequence,
    clean_sequence,
    compute_similarity,
    compute_stats,
    format_alignment,
    theoretical_complexity,
    generate_sample_fasta,
)

# ─────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Genome Alignment Visualiser",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for a bioinformatics-lab aesthetic ─────────────
st.markdown("""
<style>
    /* Font & background */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stCode, .stCodeBlock, code, pre {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.82rem !important;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #0f2027 0%, #1a3a4a 100%);
        border: 1px solid rgba(0,212,170,0.2);
        border-radius: 10px;
        padding: 12px 16px;
    }
    [data-testid="metric-container"] label {
        color: #00d4aa !important;
        font-size: 0.75rem !important;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.4rem !important;
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: #0d1b2a;
        border-right: 1px solid #00d4aa22;
    }
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #00d4aa;
        font-size: 0.8rem;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-top: 1.2rem;
    }

    /* Tab labels */
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.9rem;
        color: #8899aa;
    }
    .stTabs [aria-selected="true"] {
        color: #00d4aa !important;
        border-bottom-color: #00d4aa !important;
    }

    /* Info / warning boxes */
    .stAlert { border-radius: 8px; }

    /* Sequence code blocks */
    .alignment-block {
        background: #0d1b2a;
        border: 1px solid rgba(0,212,170,0.2);
        border-radius: 8px;
        padding: 16px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        color: #e0f0ff;
        white-space: pre;
        overflow-x: auto;
    }

    /* Header bar */
    .app-header {
        background: linear-gradient(90deg, #0d1b2a 0%, #0a2a20 100%);
        border-bottom: 2px solid #00d4aa;
        padding: 1rem 2rem;
        margin-bottom: 1.5rem;
        border-radius: 0 0 8px 8px;
    }
    .app-header h1 { color: #00d4aa; font-size: 1.6rem; margin: 0; }
    .app-header p  { color: #8899aa; font-size: 0.85rem; margin: 0.3rem 0 0 0; }
</style>
""", unsafe_allow_html=True)

# ── App header ────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <h1>🧬 Genome Sequence Alignment Visualiser</h1>
  <p>DAA Course Project · Dynamic Programming · Divide &amp; Conquer · Greedy Heuristics</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Session state initialisation
# ─────────────────────────────────────────────
for key in ("result", "seq1", "seq2", "compare_results"):
    if key not in st.session_state:
        st.session_state[key] = None


# ─────────────────────────────────────────────
# SIDEBAR — Inputs & Scoring
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📥 Input")

    input_method = st.radio(
        "Input Method",
        ["✍️ Manual Text", "📂 FASTA File"],
        horizontal=True,
    )
    seq_type = st.radio(
        "Sequence Type",
        ["DNA", "Protein"],
        horizontal=True,
    )

    raw1, raw2 = "", ""

    if input_method == "✍️ Manual Text":
        raw1 = st.text_area("Sequence 1", "ACGTACGTGACG",    height=80)
        raw2 = st.text_area("Sequence 2", "ACGTTCGTGATG",    height=80)

        # Sample sequences
        with st.expander("🧪 Load Sample Sequences"):
            samples = {
                "Short DNA (similar)":     ("ACGTACGT", "ACGTTCGT"),
                "Medium DNA (divergent)":  ("GCATGCATGCAT", "CATTGCATCATG"),
                "Protein (short)":         ("HEAGAWGHEE", "PAWHEAE"),
                "DNA with indels":         ("AGTACGCA", "TATGC"),
            }
            for label, (s1, s2) in samples.items():
                if st.button(label, use_container_width=True):
                    st.session_state["_sample"] = (s1, s2)

        # Reload samples via session state
        if "_sample" in st.session_state:
            s1, s2 = st.session_state.pop("_sample")
            raw1, raw2 = s1, s2

    else:
        uploaded = st.file_uploader(
            "Upload .fasta / .fa file",
            type=["fasta", "fa", "txt"],
        )
        if uploaded:
            try:
                seqs = parse_fasta_file(uploaded)
                keys = list(seqs.keys())
                if len(keys) >= 2:
                    raw1 = seqs[keys[0]]
                    raw2 = seqs[keys[1]]
                    st.success(
                        f"✅ {keys[0]} ({len(raw1)} chars)  |  "
                        f"{keys[1]} ({len(raw2)} chars)"
                    )
                    if len(keys) > 2:
                        st.info(f"Note: {len(keys)-2} additional sequence(s) ignored.")
                else:
                    st.error("FASTA must contain ≥ 2 sequences.")
            except ValueError as e:
                st.error(str(e))

    # ── Scoring parameters ───────────────────────────────────
    st.markdown("### ⚙️ Scoring")
    match_score  = st.slider("Match Score",      min_value=1,   max_value=10, value=2)
    mismatch_pen = st.slider("Mismatch Penalty", min_value=-10, max_value=-1, value=-1)
    gap_pen      = st.slider("Gap Penalty",      min_value=-10, max_value=-1, value=-2)

    # ── Algorithm selection ──────────────────────────────────
    st.markdown("### 🔬 Algorithm")
    algorithm = st.selectbox(
        "Choose Algorithm",
        [
            "Needleman-Wunsch (Global DP)",
            "Smith-Waterman (Local DP)",
            "Hirschberg (D&C Global)",
            "Seed-and-Extend (Greedy Local)",
        ],
    )

    k_mer    = 3
    dropoff  = 5
    if algorithm == "Seed-and-Extend (Greedy Local)":
        k_mer   = st.slider("K-mer Seed Length",  min_value=2, max_value=8,  value=3)
        dropoff = st.slider("Drop-off Threshold", min_value=1, max_value=20, value=5)

    st.markdown("---")
    run_btn = st.button("▶ Run Alignment", type="primary", use_container_width=True)

    # ── Sequence length guard ────────────────────────────────
    MAX_LEN = 300
    seq1 = clean_sequence(raw1)
    seq2 = clean_sequence(raw2)


# ─────────────────────────────────────────────
# Helper: build & run algorithm
# ─────────────────────────────────────────────
def get_scoring() -> ScoringEngine:
    return ScoringEngine(match=match_score, mismatch=mismatch_pen, gap=gap_pen)


def run_single(algo_name: str, s1: str, s2: str,
               scoring: ScoringEngine) -> AlignmentResult:
    """Dispatch to the correct algorithm class."""
    if "Needleman" in algo_name:
        return NeedlemanWunsch(scoring).align(s1, s2)
    elif "Smith" in algo_name:
        return SmithWaterman(scoring).align(s1, s2)
    elif "Hirschberg" in algo_name:
        alg = Hirschberg(scoring)
        res = alg.align(s1, s2)
        return res
    else:
        return SeedAndExtend(scoring, k=k_mer, dropoff=dropoff).align(s1, s2)


# ─────────────────────────────────────────────
# Validation helper
# ─────────────────────────────────────────────
def validate_inputs(s1: str, s2: str, stype: str):
    if not s1 or not s2:
        return False, "Both sequences must be provided."
    ok1, msg1 = validate_sequence(s1, stype)
    ok2, msg2 = validate_sequence(s2, stype)
    if not ok1:
        return False, f"Sequence 1: {msg1}"
    if not ok2:
        return False, f"Sequence 2: {msg2}"
    if len(s1) > MAX_LEN or len(s2) > MAX_LEN:
        return False, (
            f"Sequences must be ≤ {MAX_LEN} characters for browser performance. "
            f"Got {len(s1)} and {len(s2)}. "
            f"Use Hirschberg or Seed-and-Extend for longer inputs."
        )
    return True, ""


# ─────────────────────────────────────────────
# Run on button press
# ─────────────────────────────────────────────
if run_btn:
    ok, err = validate_inputs(seq1, seq2, seq_type)
    if not ok:
        st.sidebar.error(err)
    else:
        scoring = get_scoring()
        with st.spinner("⏳ Running alignment…"):
            try:
                result = run_single(algorithm, seq1, seq2, scoring)
                st.session_state.result = result
                st.session_state.seq1   = seq1
                st.session_state.seq2   = seq2
                st.sidebar.success("✅ Alignment complete!")
            except Exception as exc:
                st.sidebar.error(f"Algorithm error: {exc}")


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab_align, tab_matrix, tab_compare = st.tabs([
    "🔬 Alignment",
    "📊 Matrix Visualisation",
    "⚡ Algorithm Comparison",
])


# ══════════════════════════════════════════════
# TAB 1 — ALIGNMENT RESULTS
# ══════════════════════════════════════════════
with tab_align:

    if st.session_state.result is None:
        st.info("👈 Enter sequences in the sidebar and click **▶ Run Alignment** to begin.")

        # Quick-start guide
        with st.expander("📖 Quick-Start Guide", expanded=True):
            st.markdown("""
**Algorithms available:**

| Algorithm | Paradigm | Scope | Space |
|---|---|---|---|
| Needleman-Wunsch | Dynamic Programming | Global | O(mn) |
| Smith-Waterman   | Dynamic Programming | Local  | O(mn) |
| Hirschberg       | Divide & Conquer   | Global | **O(m+n)** |
| Seed-and-Extend  | Greedy Heuristic   | Local  | O(n) |

**DP Recurrence (NW / SW):**
```
F(i,j) = max(
    F(i-1, j-1) + s(xᵢ, yⱼ),    # match / mismatch
    F(i-1, j)   + d,              # gap in seq2
    F(i,   j-1) + d               # gap in seq1
)
```
- NW initialises F(i,0)=i·d, F(0,j)=j·d  
- SW replaces max(…) with max(0, …) and traces back from the global maximum cell
""")
    else:
        result: AlignmentResult = st.session_state.result
        s1 = st.session_state.seq1
        s2 = st.session_state.seq2

        # ── Metrics row ──────────────────────────────────────
        stats     = compute_stats(result.seq1_aligned, result.seq2_aligned)
        sim       = stats.get("identity_pct", 0.0)
        m, n      = len(s1), len(s2)

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Alignment Score",  f"{result.score:.1f}")
        col2.metric("% Identity",       f"{sim:.1f}%")
        col3.metric("Matches",          stats.get("matches", 0))
        col4.metric("Time (ms)",        f"{result.time_taken * 1000:.3f}")
        col5.metric("Memory (KB)",      f"{result.peak_memory_kb:.1f}")

        st.caption(f"**Algorithm:** {result.algorithm}  |  "
                   f"Seq1 = {m} bp  |  Seq2 = {n} bp")

        # ── Aligned sequences ────────────────────────────────
        st.subheader("Aligned Sequences")
        formatted = format_alignment(
            result.seq1_aligned,
            result.seq2_aligned,
            label1="Seq1",
            label2="Seq2",
        )
        st.markdown(
            f'<div class="alignment-block">{formatted}</div>',
            unsafe_allow_html=True,
        )

        # Download buttons
        dl_col1, dl_col2 = st.columns(2)
        fasta_dl = generate_sample_fasta(
            result.seq1_aligned, result.seq2_aligned,
            id1="aligned_seq1", id2="aligned_seq2"
        )
        dl_col1.download_button(
            "⬇️ Download Aligned FASTA",
            fasta_dl,
            file_name="alignment.fasta",
            mime="text/plain",
        )
        dl_col2.download_button(
            "⬇️ Download Raw Alignment Text",
            formatted,
            file_name="alignment.txt",
            mime="text/plain",
        )

        # ── Detailed stats ───────────────────────────────────
        st.subheader("Alignment Statistics")
        scol1, scol2 = st.columns(2)

        with scol1:
            st.markdown("**Residue Breakdown**")
            breakdown = {
                "Matches":    stats.get("matches", 0),
                "Mismatches": stats.get("mismatches", 0),
                "Gaps":       stats.get("gaps", 0),
            }
            fig_pie = px.pie(
                names=list(breakdown.keys()),
                values=list(breakdown.values()),
                color_discrete_map={
                    "Matches":    "#00d4aa",
                    "Mismatches": "#ff6b6b",
                    "Gaps":       "#ffd93d",
                },
                hole=0.4,
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor ="rgba(0,0,0,0)",
                font_color   ="#cdd6f4",
                height       = 280,
                margin       = dict(t=20, b=20, l=20, r=20),
                showlegend   = True,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with scol2:
            st.markdown("**Complexity Analysis**")
            complexity = theoretical_complexity(m, n)
            algo_key   = (
                "Needleman-Wunsch" if "Needleman" in result.algorithm
                else "Smith-Waterman" if "Smith" in result.algorithm
                else "Hirschberg"   if "Hirschberg" in result.algorithm
                else "Seed-and-Extend"
            )
            c = complexity.get(algo_key, {})
            st.markdown(f"""
| Metric | Value |
|--------|-------|
| **Time Complexity**  | `{c.get('time',  '—')}` |
| **Space Complexity** | `{c.get('space', '—')}` |
| **Actual Time**      | `{result.time_taken * 1000:.4f} ms` |
| **Peak Memory**      | `{result.peak_memory_kb:.2f} KB` |
| **Alignment Length** | `{stats.get('length', 0)}` |
| **Coverage**         | `{stats.get('coverage_pct', 0):.1f}%` |
""")

        # ── NW/SW: show recurrence detail ────────────────────
        if "Needleman" in result.algorithm or "Smith" in result.algorithm:
            with st.expander("📐 Recurrence Relation Detail"):
                st.latex(r"""
F(i,j) = \max \begin{cases}
F(i-1,\,j-1) + s(x_i,\,y_j) & \text{(diagonal: match/mismatch)} \\
F(i-1,\,j)   + d             & \text{(up: gap in Seq2)} \\
F(i,\,j-1)   + d             & \text{(left: gap in Seq1)}
\end{cases}
""")
                st.markdown(f"""
**Scoring parameters used:**  
- Match:     `+{match_score}`  
- Mismatch:  `{mismatch_pen}`  
- Gap (d):   `{gap_pen}`  

**Boundary conditions:**  
- `F(i, 0) = i × {gap_pen}` (aligning i residues against all gaps)  
- `F(0, j) = j × {gap_pen}`  
{"- Smith-Waterman: all values floored at 0 (local alignment resets)" if "Smith" in result.algorithm else ""}
""")


# ══════════════════════════════════════════════
# TAB 2 — MATRIX VISUALISATION
# ══════════════════════════════════════════════
with tab_matrix:
    st.header("DP Scoring Matrix & Traceback")

    if st.session_state.result is None:
        st.info("Run an alignment first to see the matrix.")
    else:
        result = st.session_state.result
        s1     = st.session_state.seq1
        s2     = st.session_state.seq2

        # ── NW / SW: full matrix available
        if result.matrix is not None:
            matrix = result.matrix
            m, n   = len(s1), len(s2)

            x_labels = ['-'] + list(s2)
            y_labels = ['-'] + list(s1)

            # ── Options ──────────────────────────────────────
            opt_col1, opt_col2 = st.columns(2)
            colorscale = opt_col1.selectbox(
                "Colour Scale",
                ["Viridis", "Plasma", "Cividis", "Turbo", "Blues", "RdBu"],
                index=0,
            )
            show_path = opt_col2.checkbox("Show Traceback Path", value=True)

            # ── Heatmap ──────────────────────────────────────
            fig_heat = go.Figure()

            # Layer 1: DP matrix heatmap
            fig_heat.add_trace(go.Heatmap(
                z              = matrix,
                x              = list(range(n + 1)),
                y              = list(range(m + 1)),
                colorscale     = colorscale,
                colorbar       = dict(
    title      = dict(
        text   = "Score",
        font   = dict(color="#cdd6f4"),
    ),
    tickfont   = dict(color="#cdd6f4"),
),
                hoverongaps    = False,
                hovertemplate  = (
                    f"seq1[%{{y}}]='%{{customdata[0]}}'  "
                    f"seq2[%{{x}}]='%{{customdata[1]}}'<br>"
                    f"Score: %{{z:.1f}}<extra></extra>"
                ),
                customdata     = [
                    [(y_labels[i] if i < len(y_labels) else '?'),
                     (x_labels[j] if j < len(x_labels) else '?')]
                    for i in range(m + 1)
                    for j in range(n + 1)
                ],
            ))

            # Layer 2: Traceback path overlay
            if show_path and result.traceback_path:
                path = result.traceback_path
                pi   = [p[0] for p in path]
                pj   = [p[1] for p in path]

                fig_heat.add_trace(go.Scatter(
                    x              = pj,
                    y              = pi,
                    mode           = "lines+markers",
                    line           = dict(color="#ff6b6b", width=3),
                    marker         = dict(
                        color      = "#ff6b6b",
                        size       = 7,
                        symbol     = "circle",
                        line       = dict(color="white", width=1),
                    ),
                    name           = "Traceback Path",
                    hovertemplate  = "Traceback: row=%{y}, col=%{x}<extra></extra>",
                ))

                # Mark start (bottom-right) and end (top-left)
                fig_heat.add_trace(go.Scatter(
                    x=[pj[0]], y=[pi[0]],
                    mode="markers",
                    marker=dict(color="#00d4aa", size=14, symbol="star"),
                    name="Start of Traceback",
                ))
                fig_heat.add_trace(go.Scatter(
                    x=[pj[-1]], y=[pi[-1]],
                    mode="markers",
                    marker=dict(color="#ffd93d", size=14, symbol="square"),
                    name="End of Traceback",
                ))

            fig_heat.update_layout(
    title      = dict(
        text   = f"DP Scoring Matrix — {result.algorithm}",
        font   = dict(color="#cdd6f4", size=15),
    ),
    xaxis      = dict(
        title        = dict(text="Sequence 2", font=dict(color="#cdd6f4")),
        tickvals     = list(range(n + 1)),
        ticktext     = x_labels,
        tickfont     = dict(family="JetBrains Mono", size=11, color="#8899aa"),
        gridcolor    = "#1e2d3d",
    ),
    yaxis      = dict(
        title        = dict(text="Sequence 1", font=dict(color="#cdd6f4")),
        tickvals     = list(range(m + 1)),
        ticktext     = y_labels,
        autorange    = "reversed",
        tickfont     = dict(family="JetBrains Mono", size=11, color="#8899aa"),
        gridcolor    = "#1e2d3d",
    ),
    paper_bgcolor = "rgba(13,27,42,1)",
    plot_bgcolor  = "rgba(13,27,42,1)",
    font          = dict(color="#cdd6f4"),
    height        = max(450, min(800, (m + 2) * 30)),
    legend        = dict(
        bgcolor    = "rgba(13,27,42,0.9)",
        bordercolor= "rgba(0,212,170,0.2)",
        borderwidth= 1,
    ),
)

            st.plotly_chart(fig_heat, use_container_width=True)

            # ── Score distribution histogram ──────────────────
            st.subheader("Score Distribution Across Matrix Cells")
            flat = matrix.flatten()
            fig_hist = px.histogram(
                x                       = flat,
                nbins                   = 30,
                labels                  = {"x": "Cell Score", "y": "Count"},
                color_discrete_sequence = ["#00d4aa"],
            )
            fig_hist.update_layout(
                paper_bgcolor = "rgba(13,27,42,1)",
                plot_bgcolor  = "rgba(13,27,42,1)",
                font_color    = "#cdd6f4",
                height        = 280,
                margin        = dict(t=20),
                xaxis         = dict(gridcolor="#1e2d3d"),
                yaxis         = dict(gridcolor="#1e2d3d"),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

            # ── Matrix data table (optional) ──────────────────
            with st.expander("📋 View Raw Score Matrix"):
                    df_matrix = pd.DataFrame(
    matrix,
    index   = [f"{i}:{y_labels[i]}" for i in range(m + 1)],
    columns = [f"{j}:{x_labels[j]}" for j in range(n + 1)],
)
                    st.dataframe(
    df_matrix.style.background_gradient(cmap="viridis", axis=None),
    use_container_width=True,
)

        # ── Hirschberg: D&C recursion tree ───────────────────
        elif result.log:
            st.subheader("Divide & Conquer Recursion Log")
            st.info(
                "Hirschberg's algorithm stores **no full matrix** "
                "(that's the linear-space trick). Below is the call tree "
                "generated during alignment — each 'split' row shows where "
                "seq1 and seq2 were divided."
            )

            # Build display DataFrame
            rows = []
            for entry in result.log:
                d      = entry.get("depth", 0)
                action = entry.get("action", "call")
                if action == "split":
                    desc = (
                        f"{'  ' * d}⤴ SPLIT: seq1 mid={entry['seq1_mid']}, "
                        f"seq2 split={entry['seq2_split']}  "
                        f"[score={entry['split_score']:.2f}]"
                    )
                else:
                    desc = (
                        f"{'  ' * d}↳ CALL: |seq1|={entry['seq1_len']}, "
                        f"|seq2|={entry['seq2_len']}  "
                        f"({entry['seq1']!r} × {entry['seq2']!r})"
                    )
                rows.append({
                    "Depth":  d,
                    "Action": action.upper(),
                    "Detail": desc,
                })

            df_log = pd.DataFrame(rows)
            st.dataframe(df_log, use_container_width=True, height=350)

            # Recursion depth histogram
            depths    = [r["Depth"] for r in rows]
            calls_per = pd.Series(depths).value_counts().sort_index()
            fig_tree  = px.bar(
                x                       = calls_per.index.tolist(),
                y                       = calls_per.values.tolist(),
                labels                  = {"x": "Recursion Depth", "y": "# Calls"},
                title                   = "Calls per Recursion Depth (D&C Tree Width)",
                color_discrete_sequence = ["#00d4aa"],
            )
            fig_tree.update_layout(
                paper_bgcolor = "rgba(13,27,42,1)",
                plot_bgcolor  = "rgba(13,27,42,1)",
                font_color    = "#cdd6f4",
                xaxis         = dict(gridcolor="#1e2d3d", dtick=1),
                yaxis         = dict(gridcolor="#1e2d3d"),
                height        = 300,
            )
            st.plotly_chart(fig_tree, use_container_width=True)

            # Space comparison bar
            m2, n2 = len(st.session_state.seq1), len(st.session_state.seq2)
            fig_space = go.Figure(go.Bar(
                x    = ["Standard NW  O(mn)", "Hirschberg  O(m+n)"],
                y    = [m2 * n2 * 8 / 1024, (m2 + n2) * 8 / 1024],
                text = [f"{m2*n2*8/1024:.1f} KB", f"{(m2+n2)*8/1024:.2f} KB"],
                textposition = "outside",
                marker_color = ["#ff6b6b", "#00d4aa"],
            ))
            fig_space.update_layout(
                title         = "Memory Footprint: Standard DP vs Hirschberg",
                yaxis_title   = "KB",
                paper_bgcolor = "rgba(13,27,42,1)",
                plot_bgcolor  = "rgba(13,27,42,1)",
                font_color    = "#cdd6f4",
                yaxis         = dict(gridcolor="#1e2d3d"),
                height        = 320,
            )
            st.plotly_chart(fig_space, use_container_width=True)

        else:
            st.info(
                "Matrix visualisation is not available for Seed-and-Extend — "
                "the greedy heuristic doesn't build a full DP matrix. "
                "Switch to Needleman-Wunsch or Smith-Waterman for the heatmap."
            )


# ══════════════════════════════════════════════
# TAB 3 — ALGORITHM COMPARISON
# ══════════════════════════════════════════════
with tab_compare:
    st.header("Compare All Algorithms")
    st.markdown(
        "Runs all four algorithms on the same sequences and benchmarks "
        "execution time, memory usage, alignment score, and sequence identity."
    )

    compare_btn = st.button(
        "🔄 Compare All Algorithms",
        type            = "primary",
        use_container_width = True,
    )

    if compare_btn:
        ok, err = validate_inputs(seq1, seq2, seq_type)
        if not ok:
            st.error(err)
        else:
            scoring = get_scoring()
            compare_configs = [
                ("NW Global",        NeedlemanWunsch(scoring).align),
                ("SW Local",         SmithWaterman(scoring).align),
                ("Hirschberg D&C",   Hirschberg(scoring).align),
                ("Seed-and-Extend",  SeedAndExtend(scoring, k=k_mer, dropoff=dropoff).align),
            ]

            results_map = {}
            progress    = st.progress(0, text="Running algorithms…")

            for idx, (name, fn) in enumerate(compare_configs):
                try:
                    results_map[name] = fn(seq1, seq2)
                except Exception as exc:
                    st.error(f"**{name}** failed: {exc}")
                progress.progress((idx + 1) / len(compare_configs), text=f"Done: {name}")

            progress.empty()
            st.session_state.compare_results = results_map

    # ── Render comparison if data exists ─────────────────────
    if st.session_state.compare_results:
        results_map = st.session_state.compare_results

        # ── Summary table ─────────────────────────────────────
        st.subheader("📊 Performance Summary")
        rows = []
        for name, r in results_map.items():
            sim = compute_similarity(r.seq1_aligned, r.seq2_aligned)
            rows.append({
                "Algorithm":    name,
                "Paradigm":     (
                    "Dynamic Programming" if "NW" in name or "SW" in name
                    else "Divide & Conquer" if "D&C" in name
                    else "Greedy Heuristic"
                ),
                "Score":        f"{r.score:.2f}",
                "Identity %":   f"{sim:.1f}",
                "Time (ms)":    f"{r.time_taken * 1000:.4f}",
                "Memory (KB)":  f"{r.peak_memory_kb:.2f}",
                "Scope":        (
                    "Global" if "NW" in name or "D&C" in name
                    else "Local"
                ),
                "Optimal":      "✅" if "Seed" not in name else "❌ Heuristic",
            })
        df_summary = pd.DataFrame(rows)
        st.dataframe(df_summary, use_container_width=True)

        # ── 4-panel bar chart comparison ──────────────────────
        st.subheader("📈 Visual Comparison")
        names      = list(results_map.keys())
        times_ms   = [r.time_taken * 1000            for r in results_map.values()]
        memories   = [r.peak_memory_kb               for r in results_map.values()]
        scores     = [r.score                        for r in results_map.values()]
        identities = [
            compute_similarity(r.seq1_aligned, r.seq2_aligned)
            for r in results_map.values()
        ]

        COLORS = ["#00d4aa", "#636EFA", "#EF553B", "#ffd93d"]

        def make_bar(x, y, title, ylabel):
            fig = go.Figure(go.Bar(
                x            = x,
                y            = y,
                marker_color = COLORS[:len(x)],
                text         = [f"{v:.3f}" for v in y],
                textposition = "outside",
            ))
            fig.update_layout(
                title         = title,
                yaxis_title   = ylabel,
                paper_bgcolor = "rgba(13,27,42,1)",
                plot_bgcolor  = "rgba(13,27,42,1)",
                font_color    = "#cdd6f4",
                yaxis         = dict(gridcolor="#1e2d3d"),
                xaxis         = dict(gridcolor="#1e2d3d"),
                showlegend    = False,
                height        = 310,
                margin        = dict(t=50, b=60),
            )
            return fig

        r1, r2 = st.columns(2)
        with r1:
            st.plotly_chart(
                make_bar(names, times_ms,   "⏱ Execution Time",     "ms"),
                use_container_width=True,
            )
        with r2:
            st.plotly_chart(
                make_bar(names, memories,   "💾 Peak Memory",        "KB"),
                use_container_width=True,
            )

        r3, r4 = st.columns(2)
        with r3:
            st.plotly_chart(
                make_bar(names, scores,     "🏆 Alignment Score",    "score"),
                use_container_width=True,
            )
        with r4:
            st.plotly_chart(
                make_bar(names, identities, "🔬 Sequence Identity",  "%"),
                use_container_width=True,
            )

        # ── Radar chart ───────────────────────────────────────
        st.subheader("🕸 Algorithm Radar (Normalised Metrics)")

        def norm(vals):
            mn, mx = min(vals), max(vals)
            return [(v - mn) / (mx - mn + 1e-9) for v in vals]

        # Lower time/memory = better → invert for radar
        t_norm   = [1 - v for v in norm(times_ms)]
        m_norm   = [1 - v for v in norm(memories)]
        s_norm   = norm(scores)
        id_norm  = norm(identities)

        categories = ["Speed", "Memory\nEfficiency", "Score", "Identity"]
        fig_radar  = go.Figure()

        for idx, name in enumerate(names):
            vals = [t_norm[idx], m_norm[idx], s_norm[idx], id_norm[idx]]
            vals.append(vals[0])   # close polygon
            fig_radar.add_trace(go.Scatterpolar(
                r     = vals,
                theta = categories + [categories[0]],
                fill  = "toself",
                name  = name,
                line  = dict(color=COLORS[idx], width=2),
                fillcolor = COLORS[idx] + "33",
            ))

        fig_radar.update_layout(
            polar         = dict(
                radialaxis = dict(
                    visible   = True,
                    range     = [0, 1],
                    tickfont  = dict(color="#8899aa", size=9),
                    gridcolor = "#1e2d3d",
                ),
                angularaxis = dict(tickfont=dict(color="#cdd6f4")),
                bgcolor     = "rgba(13,27,42,1)",
            ),
            paper_bgcolor = "rgba(13,27,42,1)",
            font_color    = "#cdd6f4",
            height        = 420,
            legend        = dict(
                bgcolor    = "rgba(13,27,42,0.9)",
                bordercolor= "rgba(0,212,170,0.2)",
                borderwidth= 1,
            ),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # ── Complexity Theory Table ────────────────────────────
        st.subheader("📐 Theoretical Complexity Summary")
        theory = pd.DataFrame([
            {
                "Algorithm":   "Needleman-Wunsch",
                "Paradigm":    "Dynamic Programming",
                "Time":        "O(mn)",
                "Space":       "O(mn)",
                "Scope":       "Global",
                "Optimal?":    "✅ Yes",
                "Notes":       "Foundation of all pairwise DP alignment",
            },
            {
                "Algorithm":   "Smith-Waterman",
                "Paradigm":    "Dynamic Programming",
                "Time":        "O(mn)",
                "Space":       "O(mn)",
                "Scope":       "Local",
                "Optimal?":    "✅ Yes",
                "Notes":       "NW variant; scores floored at 0",
            },
            {
                "Algorithm":   "Hirschberg",
                "Paradigm":    "Divide & Conquer + DP",
                "Time":        "O(mn)",
                "Space":       "O(m+n) ✓",
                "Scope":       "Global",
                "Optimal?":    "✅ Yes",
                "Notes":       "Same result as NW; uses 2 rolling rows",
            },
            {
                "Algorithm":   "Seed-and-Extend",
                "Paradigm":    "Greedy Heuristic",
                "Time":        "O(n + k·L)",
                "Space":       "O(n)",
                "Scope":       "Local",
                "Optimal?":    "❌ Heuristic",
                "Notes":       "Basis of BLAST; fast but not guaranteed optimal",
            },
        ])
        st.dataframe(theory, use_container_width=True)

    else:
        st.info("👆 Click **Compare All Algorithms** to start the benchmark.")
