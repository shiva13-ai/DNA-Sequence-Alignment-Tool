# 🧬 DNA Sequence Alignment Tool

An interactive web application for pairwise genome sequence alignment, built as a **Design and Analysis of Algorithms (DAA)** course project at Vasavi College of Engineering.

## 🔬 Algorithms Implemented

| Algorithm | Paradigm | Scope | Time | Space |
|---|---|---|---|---|
| Needleman-Wunsch | Dynamic Programming | Global | O(mn) | O(mn) |
| Smith-Waterman | Dynamic Programming | Local | O(mn) | O(mn) |
| Hirschberg | Divide & Conquer | Global | O(mn) | **O(m+n)** |
| Seed-and-Extend | Greedy Heuristic | Local | O(n) | O(n) |

## 🚀 Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## 📊 Features
- Interactive DP scoring matrix heatmap with traceback overlay
- FASTA file upload support
- Adjustable match / mismatch / gap penalties
- Algorithm comparison dashboard (time, memory, score, identity)
- Recursion tree visualisation for Hirschberg's D&C

## 🛠 Tech Stack
Python · Streamlit · NumPy · Plotly · Pandas