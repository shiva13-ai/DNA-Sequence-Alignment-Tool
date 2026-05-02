"""
utils.py — Utility Functions for Genome Alignment Visualiser
=============================================================
Includes:
  • FASTA file parser (handles multi-sequence files, comments, wrapping)
  • Sequence validation (DNA / Protein alphabets)
  • Alignment similarity & identity statistics
  • Pretty-printer for terminal / Streamlit code blocks
  • Complexity formula helpers
"""

import re
import io
from typing import Dict, List, Tuple, Optional


# ─────────────────────────────────────────────
# FASTA Parser
# ─────────────────────────────────────────────
def parse_fasta(content: str) -> Dict[str, str]:
    """
    Parse a FASTA-formatted string and return an ordered dict
        { sequence_id : sequence_string }

    FASTA format rules handled:
      • Header lines start with '>'
      • Comment lines start with ';' (ignored)
      • Sequence may be spread over multiple lines (concatenated)
      • Whitespace inside sequence lines is stripped
      • Ambiguity codes (N, X, *) are preserved
      • Sequence is upper-cased on return

    Parameters
    ----------
    content : str  — raw text from file.read() or st.text_area

    Returns
    -------
    dict  { id → sequence }

    Raises
    ------
    ValueError  if the file contains no recognisable sequences
    """
    sequences: Dict[str, str] = {}
    current_id:  Optional[str] = None
    current_seq: List[str]     = []

    for raw_line in content.splitlines():
        line = raw_line.strip()

        if not line or line.startswith(';'):
            # Blank or FASTA comment — skip
            continue

        if line.startswith('>'):
            # Save any previously accumulated sequence
            if current_id is not None:
                sequences[current_id] = ''.join(current_seq).upper()

            # New header: use first token as the ID, rest as description
            header      = line[1:].strip()
            current_id  = header.split()[0] if header else f"seq_{len(sequences)+1}"
            current_seq = []
        else:
            if current_id is None:
                # Sequence data before any header — treat as unnamed
                current_id  = "seq_1"
                current_seq = []
            # Remove inline digits, spaces (some FASTA writers add them)
            cleaned = re.sub(r'[^A-Za-z\-\*]', '', line)
            current_seq.append(cleaned)

    # Flush last record
    if current_id is not None and current_seq:
        sequences[current_id] = ''.join(current_seq).upper()

    if not sequences:
        raise ValueError(
            "No sequences found in the file. "
            "Make sure it is valid FASTA format (headers start with '>')."
        )

    return sequences


def parse_fasta_file(file_obj: io.BytesIO) -> Dict[str, str]:
    """Wrapper that decodes a binary file object before parsing."""
    try:
        content = file_obj.read().decode("utf-8")
    except UnicodeDecodeError:
        content = file_obj.read().decode("latin-1")
    return parse_fasta(content)


# ─────────────────────────────────────────────
# Sequence Validation
# ─────────────────────────────────────────────

_DNA_ALPHABET     = set("ACGTURYSWKMBDHVN-")
_PROTEIN_ALPHABET = set("ACDEFGHIKLMNPQRSTVWYBZX*-")

def validate_sequence(seq: str, seq_type: str = "DNA") -> Tuple[bool, str]:
    """
    Validate a sequence string against the chosen alphabet.

    Parameters
    ----------
    seq      : sequence string (raw, before upper-casing)
    seq_type : "DNA" | "Protein"

    Returns
    -------
    (is_valid: bool, message: str)
    """
    seq = seq.upper().replace(' ', '').replace('\n', '').replace('\r', '')

    if not seq:
        return False, "Sequence is empty."

    if seq_type == "DNA":
        invalid = set(seq) - _DNA_ALPHABET
        if invalid:
            chars = ', '.join(sorted(invalid))
            return False, f"Invalid DNA characters: {chars}"
        return True, f"Valid DNA sequence ({len(seq)} bp)"

    elif seq_type == "Protein":
        invalid = set(seq) - _PROTEIN_ALPHABET
        if invalid:
            chars = ', '.join(sorted(invalid))
            return False, f"Invalid protein characters: {chars}"
        return True, f"Valid protein sequence ({len(seq)} aa)"

    return False, f"Unknown sequence type: {seq_type}"


def clean_sequence(seq: str) -> str:
    """Strip whitespace and newlines; convert to uppercase."""
    return re.sub(r'\s+', '', seq).upper()


# ─────────────────────────────────────────────
# Alignment Statistics
# ─────────────────────────────────────────────

def compute_similarity(a1: str, a2: str) -> float:
    """
    Percentage identity between two aligned sequences.

    Identity = matched residues / aligned columns (excl. double-gap columns).
    """
    if not a1 or not a2 or len(a1) != len(a2):
        return 0.0

    matches = 0
    aligned = 0

    for c1, c2 in zip(a1, a2):
        if c1 == '-' and c2 == '-':
            continue          # double gap — ignore column
        aligned += 1
        if c1 == c2 and c1 != '-':
            matches += 1

    return (matches / aligned * 100) if aligned else 0.0


def compute_stats(a1: str, a2: str) -> Dict[str, object]:
    """
    Compute detailed alignment statistics.

    Returns
    -------
    dict with keys:
      length, matches, mismatches, gaps, identity_pct, coverage_pct
    """
    if len(a1) != len(a2):
        return {}

    length     = len(a1)
    matches    = sum(1 for c1, c2 in zip(a1, a2) if c1 == c2 and c1 != '-')
    gaps       = sum(1 for c1, c2 in zip(a1, a2) if c1 == '-' or c2 == '-')
    mismatches = length - matches - gaps
    aligned    = length - sum(1 for c1, c2 in zip(a1, a2) if c1 == '-' and c2 == '-')

    return {
        "length":       length,
        "matches":      matches,
        "mismatches":   mismatches,
        "gaps":         gaps,
        "identity_pct": round(matches / aligned * 100, 2) if aligned else 0.0,
        "coverage_pct": round(aligned / length * 100, 2) if length else 0.0,
    }


# ─────────────────────────────────────────────
# Pretty Alignment Formatter
# ─────────────────────────────────────────────

def format_alignment(
    a1:         str,
    a2:         str,
    label1:     str = "Seq1",
    label2:     str = "Seq2",
    line_width: int = 60,
) -> str:
    """
    Produce a BLAST-style formatted alignment string.

    Example output (60-char lines):
        Seq1: ACGT-ACGT
              |||| ||||
        Seq2: ACGTTACGT

    Parameters
    ----------
    a1, a2      : aligned sequences (equal length, may contain '-')
    label1/2    : display labels for each sequence
    line_width  : characters per display line
    """
    if not a1 or not a2:
        return "(no alignment)"

    lines     = []
    max_label = max(len(label1), len(label2)) + 2

    for start in range(0, len(a1), line_width):
        chunk1 = a1[start:start + line_width]
        chunk2 = a2[start:start + line_width]

        # Middle bar: | for matches, : for conservative, ' ' for gaps/mismatch
        bar = ''.join(
            '|' if c1 == c2 and c1 != '-' else ' '
            for c1, c2 in zip(chunk1, chunk2)
        )

        pad1 = label1.ljust(max_label)
        pad2 = label2.ljust(max_label)
        padb = ' ' * max_label

        lines.append(f"{pad1} {chunk1}")
        lines.append(f"{padb} {bar}")
        lines.append(f"{pad2} {chunk2}")
        lines.append("")   # blank separator between blocks

    return '\n'.join(lines).rstrip()


# ─────────────────────────────────────────────
# Complexity Helpers
# ─────────────────────────────────────────────

def theoretical_complexity(m: int, n: int) -> Dict[str, str]:
    """
    Return human-readable complexity strings for each algorithm.

    Parameters
    ----------
    m, n : lengths of the two sequences
    """
    mn = m * n
    return {
        "Needleman-Wunsch": {
            "time":  f"O(mn) = {mn:,} ops",
            "space": f"O(mn) = {mn * 8:,} bytes  ({mn * 8 / 1024:.1f} KB)",
        },
        "Smith-Waterman": {
            "time":  f"O(mn) = {mn:,} ops",
            "space": f"O(mn) = {mn * 8:,} bytes  ({mn * 8 / 1024:.1f} KB)",
        },
        "Hirschberg": {
            "time":  f"O(mn) = {mn:,} ops",
            "space": f"O(m+n) = {(m + n) * 8:,} bytes  ({(m+n)*8/1024:.2f} KB)  ✓ linear",
        },
        "Seed-and-Extend": {
            "time":  f"O(n + k·L) ≈ sub-quadratic (avg case)",
            "space": f"O(n) = {n * 8:,} bytes  (index only)",
        },
    }


def generate_sample_fasta(seq1: str, seq2: str,
                           id1: str = "seq1",
                           id2: str = "seq2") -> str:
    """Generate a FASTA string from two raw sequences (for download)."""
    def wrap(s: str, w: int = 60) -> str:
        return '\n'.join(s[i:i+w] for i in range(0, len(s), w))

    return f">{id1}\n{wrap(seq1)}\n\n>{id2}\n{wrap(seq2)}\n"
