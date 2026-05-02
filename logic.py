"""
logic.py — Genome Sequence Alignment Algorithms
================================================
DAA Paradigms Implemented:
  1. Dynamic Programming   → Needleman-Wunsch (Global), Smith-Waterman (Local)
  2. Divide & Conquer      → Hirschberg's Algorithm (Space-Efficient Global)
  3. Greedy Heuristic      → Seed-and-Extend (BLAST-style)

Mathematical Foundation (DP Recurrence):
  F(i,j) = max(
      F(i-1, j-1) + s(xᵢ, yⱼ),   ← diagonal: match/mismatch
      F(i-1, j)   + d,              ← up:       gap in seq2
      F(i,   j-1) + d               ← left:     gap in seq1
  )
"""

import numpy as np
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any


# ─────────────────────────────────────────────
# Data container for all alignment outputs
# ─────────────────────────────────────────────
@dataclass
class AlignmentResult:
    seq1_aligned:   str
    seq2_aligned:   str
    score:          float
    matrix:         Optional[np.ndarray]           # Full DP table (None for D&C)
    traceback_path: Optional[List[Tuple[int,int]]] # Cells on optimal path
    time_taken:     float                          # Wall-clock seconds
    peak_memory_kb: float                          # Peak heap (KB)
    algorithm:      str                            # Human-readable name
    log:            List[Dict[str, Any]] = field(default_factory=list)  # D&C call log


# ─────────────────────────────────────────────
# Scoring Engine — Substitution Matrix
# ─────────────────────────────────────────────
class ScoringEngine:
    """
    Modular scoring function for sequence alignment.

    For DNA  → uses flat match/mismatch model.
    For protein → same model, but can be extended to BLOSUM/PAM in future.

    Parameters
    ----------
    match    : reward for identical residues
    mismatch : penalty for different residues (negative)
    gap      : linear gap penalty (negative)
    """

    def __init__(self, match: int = 2, mismatch: int = -1, gap: int = -2):
        self.match    = match
        self.mismatch = mismatch
        self.gap      = gap

    def score(self, a: str, b: str) -> int:
        """Return substitution score for residue pair (a, b)."""
        return self.match if a.upper() == b.upper() else self.mismatch

    def __repr__(self) -> str:
        return (f"ScoringEngine(match={self.match}, "
                f"mismatch={self.mismatch}, gap={self.gap})")


# ─────────────────────────────────────────────
# 1. NEEDLEMAN-WUNSCH  (Global DP)
# ─────────────────────────────────────────────
class NeedlemanWunsch:
    """
    Global pairwise sequence alignment via Needleman-Wunsch (1970).

    ┌─────────────────────────────────────────────────────────────┐
    │  DAA PRINCIPLE: Dynamic Programming                         │
    │  ─────────────────────────────────────────────────────────  │
    │  • Optimal Substructure: F(i,j) built from optimal F(i-1,*) │
    │  • Overlapping Subproblems: each (i,j) cell computed once   │
    │  • Memoization: the (m+1)×(n+1) matrix IS the memo table    │
    │  • Bottom-up fill: eliminates redundant recursion           │
    │                                                             │
    │  Recurrence:                                                │
    │    F(i,j) = max( F(i-1,j-1) + s(xᵢ,yⱼ),                   │
    │                  F(i-1,j)   + d,                            │
    │                  F(i,j-1)   + d )                           │
    │  Base:  F(i,0) = i·d,  F(0,j) = j·d                        │
    │                                                             │
    │  Time : O(mn)   Space: O(mn)                                │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, scoring: ScoringEngine):
        self.scoring = scoring

    def align(self, seq1: str, seq2: str) -> AlignmentResult:
        tracemalloc.start()
        t0 = time.perf_counter()

        m, n = len(seq1), len(seq2)

        # ── MEMOIZATION TABLE ─────────────────────────────────
        # F[i][j] = optimal score aligning seq1[:i] with seq2[:j]
        # This matrix IS the DP memo table — each cell is computed
        # exactly once using previously-solved subproblems.
        F = np.full((m + 1, n + 1), 0.0)

        # Initialise boundary conditions (linear gap penalties)
        for i in range(m + 1):
            F[i][0] = i * self.scoring.gap   # gap entire seq2 prefix
        for j in range(n + 1):
            F[0][j] = j * self.scoring.gap   # gap entire seq1 prefix

        # ── BOTTOM-UP DP FILL ─────────────────────────────────
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                diag = F[i-1][j-1] + self.scoring.score(seq1[i-1], seq2[j-1])
                up   = F[i-1][j]   + self.scoring.gap   # delete from seq1
                left = F[i][j-1]   + self.scoring.gap   # insert into seq1
                # Core recurrence — optimal choice among 3 moves
                F[i][j] = max(diag, up, left)

        # ── TRACEBACK ─────────────────────────────────────────
        a1, a2, path = self._traceback(F, seq1, seq2)

        elapsed = time.perf_counter() - t0
        _, peak  = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return AlignmentResult(
            seq1_aligned   = a1,
            seq2_aligned   = a2,
            score          = float(F[m][n]),
            matrix         = F,
            traceback_path = path,
            time_taken     = elapsed,
            peak_memory_kb = peak / 1024,
            algorithm      = "Needleman-Wunsch (Global DP)",
        )

    def _traceback(
        self,
        F:    np.ndarray,
        seq1: str,
        seq2: str,
    ) -> Tuple[str, str, List[Tuple[int, int]]]:
        """Walk backwards from F[m][n] to F[0][0] to reconstruct alignment."""
        i, j     = len(seq1), len(seq2)
        a1, a2   = [], []
        path     = [(i, j)]

        while i > 0 or j > 0:
            if (i > 0 and j > 0 and
                    np.isclose(F[i][j],
                               F[i-1][j-1] + self.scoring.score(seq1[i-1], seq2[j-1]))):
                a1.append(seq1[i-1])
                a2.append(seq2[j-1])
                i -= 1; j -= 1
            elif i > 0 and np.isclose(F[i][j], F[i-1][j] + self.scoring.gap):
                a1.append(seq1[i-1])
                a2.append('-')
                i -= 1
            else:
                a1.append('-')
                a2.append(seq2[j-1])
                j -= 1
            path.append((i, j))

        return ''.join(reversed(a1)), ''.join(reversed(a2)), path


# ─────────────────────────────────────────────
# 2. SMITH-WATERMAN  (Local DP)
# ─────────────────────────────────────────────
class SmithWaterman:
    """
    Local pairwise sequence alignment via Smith-Waterman (1981).

    ┌─────────────────────────────────────────────────────────────┐
    │  DAA PRINCIPLE: Dynamic Programming (Local Variant)         │
    │  ─────────────────────────────────────────────────────────  │
    │  Key difference from NW: scores are floored at 0, so        │
    │  negative-scoring regions don't propagate — alignment       │
    │  starts fresh from any cell.                                │
    │                                                             │
    │  Recurrence:                                                │
    │    H(i,j) = max( 0,                   ← restart here        │
    │                  H(i-1,j-1)+s(xᵢ,yⱼ),                     │
    │                  H(i-1,j)+d,                                │
    │                  H(i,j-1)+d )                               │
    │  Traceback starts at argmax(H), stops when H[i][j] = 0      │
    │                                                             │
    │  Time: O(mn)   Space: O(mn)                                 │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, scoring: ScoringEngine):
        self.scoring = scoring

    def align(self, seq1: str, seq2: str) -> AlignmentResult:
        tracemalloc.start()
        t0 = time.perf_counter()

        m, n = len(seq1), len(seq2)
        H = np.zeros((m + 1, n + 1))   # All zeros — no negative boundary

        max_score = 0.0
        max_pos   = (0, 0)

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                diag = H[i-1][j-1] + self.scoring.score(seq1[i-1], seq2[j-1])
                up   = H[i-1][j]   + self.scoring.gap
                left = H[i][j-1]   + self.scoring.gap
                # LOCAL key: never allow negative values (floor at 0)
                H[i][j] = max(0.0, diag, up, left)

                # Track position of global maximum (best local alignment end)
                if H[i][j] > max_score:
                    max_score = H[i][j]
                    max_pos   = (i, j)

        # Traceback from max cell, stop at 0
        a1, a2, path = self._traceback(H, seq1, seq2, max_pos)

        elapsed = time.perf_counter() - t0
        _, peak  = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return AlignmentResult(
            seq1_aligned   = a1,
            seq2_aligned   = a2,
            score          = max_score,
            matrix         = H,
            traceback_path = path,
            time_taken     = elapsed,
            peak_memory_kb = peak / 1024,
            algorithm      = "Smith-Waterman (Local DP)",
        )

    def _traceback(
        self,
        H:         np.ndarray,
        seq1:      str,
        seq2:      str,
        start_pos: Tuple[int, int],
    ) -> Tuple[str, str, List[Tuple[int, int]]]:
        i, j   = start_pos
        a1, a2 = [], []
        path   = [(i, j)]

        while i > 0 and j > 0 and H[i][j] > 0:
            if np.isclose(H[i][j], H[i-1][j-1] + self.scoring.score(seq1[i-1], seq2[j-1])):
                a1.append(seq1[i-1])
                a2.append(seq2[j-1])
                i -= 1; j -= 1
            elif np.isclose(H[i][j], H[i-1][j] + self.scoring.gap):
                a1.append(seq1[i-1])
                a2.append('-')
                i -= 1
            else:
                a1.append('-')
                a2.append(seq2[j-1])
                j -= 1
            path.append((i, j))

        return ''.join(reversed(a1)), ''.join(reversed(a2)), path


# ─────────────────────────────────────────────
# 3. HIRSCHBERG'S ALGORITHM  (D&C + DP)
# ─────────────────────────────────────────────
class Hirschberg:
    """
    Space-Efficient Global Alignment via Hirschberg (1975).

    ┌─────────────────────────────────────────────────────────────┐
    │  DAA PRINCIPLE: Divide & Conquer + Dynamic Programming      │
    │  ─────────────────────────────────────────────────────────  │
    │  The DIVIDE step:                                           │
    │    • Split seq1 at its midpoint  mid = len(seq1) // 2       │
    │    • Compute NW last-row forward  for seq1[:mid] vs seq2    │
    │    • Compute NW last-row backward for rev(seq1[mid:]) vs    │
    │      rev(seq2)                                              │
    │    • Combine → find split index in seq2 that maximises      │
    │      the total score                                        │
    │                                                             │
    │  The CONQUER step:                                          │
    │    • Recurse on (seq1[:mid], seq2[:split])                  │
    │    • Recurse on (seq1[mid:], seq2[split:])                  │
    │    • Concatenate results                                    │
    │                                                             │
    │  Key Insight: only the last row of NW is needed at each     │
    │  level → O(n) space per level vs O(mn) in standard NW.     │
    │  Total space across all recursion levels: O(m + n) ✓       │
    │                                                             │
    │  Time : O(mn)     Space: O(m + n)  ← linear!               │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, scoring: ScoringEngine):
        self.scoring = scoring
        self._log: List[Dict[str, Any]] = []

    def align(self, seq1: str, seq2: str) -> AlignmentResult:
        tracemalloc.start()
        t0       = time.perf_counter()
        self._log = []

        a1, a2  = self._hirschberg(seq1, seq2, depth=0)
        score   = self._score_aligned(a1, a2)

        elapsed = time.perf_counter() - t0
        _, peak  = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return AlignmentResult(
            seq1_aligned   = a1,
            seq2_aligned   = a2,
            score          = score,
            matrix         = None,          # ← No full matrix kept (linear space!)
            traceback_path = None,
            time_taken     = elapsed,
            peak_memory_kb = peak / 1024,
            algorithm      = "Hirschberg (D&C Space-Efficient Global)",
            log            = self._log,
        )

    # ── Last-row NW scorer (O(n) space) ──────────────────────
    def _nw_last_row(self, seq1: str, seq2: str) -> np.ndarray:
        """
        Compute only the final row of the NW scoring matrix.
        Uses two rolling rows (prev, curr) instead of the full table.
        This is the space-saving kernel of Hirschberg's method.
        """
        m, n = len(seq1), len(seq2)
        prev = np.array([j * self.scoring.gap for j in range(n + 1)], dtype=float)
        curr = np.zeros(n + 1, dtype=float)

        for i in range(1, m + 1):
            curr[0] = i * self.scoring.gap
            for j in range(1, n + 1):
                diag    = prev[j-1] + self.scoring.score(seq1[i-1], seq2[j-1])
                up      = prev[j]   + self.scoring.gap
                left    = curr[j-1] + self.scoring.gap
                curr[j] = max(diag, up, left)
            prev, curr = curr, prev   # swap, reuse array

        return prev   # final row

    # ── Recursive D&C ────────────────────────────────────────
    def _hirschberg(
        self,
        seq1:  str,
        seq2:  str,
        depth: int,
    ) -> Tuple[str, str]:
        m, n = len(seq1), len(seq2)

        # Log this recursive call for the visualisation tab
        self._log.append({
            "depth":       depth,
            "seq1_len":    m,
            "seq2_len":    n,
            "seq1":        (seq1[:12] + "…") if m > 12 else seq1,
            "seq2":        (seq2[:12] + "…") if n > 12 else seq2,
            "action":      "call",
        })

        # ── Base cases ────────────────────────────────────────
        if m == 0:
            return ('-' * n, seq2)      # seq1 is entirely gaps
        if n == 0:
            return (seq1, '-' * m)      # seq2 is entirely gaps
        if m == 1:
            return self._base_single(seq1[0], seq2)   # single-char NW

        # ── DIVIDE ────────────────────────────────────────────
        mid = m // 2    # ← THE SPLIT POINT in seq1

        # Forward  NW score-row for the top half of seq1
        row_fwd = self._nw_last_row(seq1[:mid],      seq2)
        # Backward NW score-row for the bottom half (reversed inputs)
        row_bwd = self._nw_last_row(seq1[mid:][::-1], seq2[::-1])

        # Combine: for each candidate split j in seq2, total score is
        #   (best score aligning seq1[:mid] with seq2[:j])
        # + (best score aligning seq1[mid:] with seq2[j:])
        combined = row_fwd + row_bwd[::-1]          # element-wise sum
        split    = int(np.argmax(combined))          # optimal j split

        self._log.append({
            "depth":        depth,
            "seq1_len":     m,
            "seq2_len":     n,
            "action":       "split",
            "seq1_mid":     mid,
            "seq2_split":   split,
            "split_score":  float(combined[split]),
        })

        # ── CONQUER ───────────────────────────────────────────
        # Recursively solve two smaller subproblems
        l1, l2 = self._hirschberg(seq1[:mid],  seq2[:split], depth + 1)
        r1, r2 = self._hirschberg(seq1[mid:],  seq2[split:], depth + 1)

        return l1 + r1, l2 + r2

    def _base_single(self, ch: str, seq2: str) -> Tuple[str, str]:
        """
        Optimal global alignment when seq1 has exactly one character.
        Scan all positions j in seq2, place ch at the best j.
        """
        n = len(seq2)
        if n == 0:
            return ch, '-'

        best_score = float('-inf')
        best_j     = 0

        for j in range(n):
            s = (j * self.scoring.gap
                 + self.scoring.score(ch, seq2[j])
                 + (n - j - 1) * self.scoring.gap)
            if s > best_score:
                best_score = s
                best_j     = j

        a1 = '-' * best_j + ch + '-' * (n - best_j - 1)
        return a1, seq2

    def _score_aligned(self, a1: str, a2: str) -> float:
        """Recompute alignment score from two aligned strings."""
        s = 0.0
        for c1, c2 in zip(a1, a2):
            if c1 == '-' or c2 == '-':
                s += self.scoring.gap
            else:
                s += self.scoring.score(c1, c2)
        return s


# ─────────────────────────────────────────────
# 4. SEED-AND-EXTEND  (Greedy Heuristic)
# ─────────────────────────────────────────────
class SeedAndExtend:
    """
    Heuristic local alignment inspired by BLAST (Altschul et al., 1990).

    ┌─────────────────────────────────────────────────────────────┐
    │  DAA PRINCIPLE: Greedy Algorithm                            │
    │  ─────────────────────────────────────────────────────────  │
    │  Phase 1 — SEED (Hash lookup)                               │
    │    • Index every k-mer in seq2: kmer → [positions]         │
    │    • Scan seq1 for matching k-mers in O(n) time            │
    │    • Each hit (i, j) is a guaranteed exact seed             │
    │                                                             │
    │  Phase 2 — EXTEND (Greedy with drop-off)                   │
    │    • Extend each seed left and right simultaneously         │
    │    • Score each step greedily (no backtracking)            │
    │    • STOP when: best_score_so_far − current_score > dropoff │
    │      → avoids wasting time in low-scoring regions          │
    │                                                             │
    │  Phase 3 — SELECT                                           │
    │    • Keep the single extension with the highest HSP score  │
    │                                                             │
    │  Time: O(n) seed + O(L·k) extend  ≪  O(mn) for most inputs │
    │  Space: O(n) for k-mer index                                │
    └─────────────────────────────────────────────────────────────┘
    """

    def __init__(self, scoring: ScoringEngine, k: int = 3, dropoff: int = 5):
        self.scoring = scoring
        self.k       = k        # seed word length
        self.dropoff = dropoff  # extension drop-off threshold

    def align(self, seq1: str, seq2: str) -> AlignmentResult:
        tracemalloc.start()
        t0 = time.perf_counter()

        m, n   = len(seq1), len(seq2)
        k      = min(self.k, m, n)   # clamp k to sequence lengths

        # ── PHASE 1: BUILD SEED INDEX ─────────────────────────
        # Hash all k-mers in seq2 for O(1) lookup
        index: Dict[str, List[int]] = {}
        for j in range(n - k + 1):
            kmer = seq2[j:j+k]
            index.setdefault(kmer, []).append(j)

        # Find all seed hits: (i in seq1, j in seq2) where seq1[i:i+k] == seq2[j:j+k]
        seeds: List[Tuple[int, int]] = []
        for i in range(m - k + 1):
            kmer = seq1[i:i+k]
            if kmer in index:
                for j in index[kmer]:
                    seeds.append((i, j))

        # Fallback: no seeds found
        if not seeds:
            elapsed = time.perf_counter() - t0
            _, peak  = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return AlignmentResult(
                seq1_aligned   = seq1,
                seq2_aligned   = '-' * len(seq1),
                score          = len(seq1) * self.scoring.gap,
                matrix         = None,
                traceback_path = None,
                time_taken     = elapsed,
                peak_memory_kb = peak / 1024,
                algorithm      = "Seed-and-Extend (Greedy, no seeds found)",
            )

        # ── PHASE 2: EXTEND EACH SEED ─────────────────────────
        best_score  = float('-inf')
        best_result = (seq1[:k], seq2[:k])

        for (si, sj) in seeds:
            a1, a2, sc = self._extend(seq1, seq2, si, sj, k)
            if sc > best_score:
                best_score  = sc
                best_result = (a1, a2)

        elapsed = time.perf_counter() - t0
        _, peak  = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        return AlignmentResult(
            seq1_aligned   = best_result[0],
            seq2_aligned   = best_result[1],
            score          = best_score,
            matrix         = None,
            traceback_path = None,
            time_taken     = elapsed,
            peak_memory_kb = peak / 1024,
            algorithm      = f"Seed-and-Extend (Greedy, k={k}, dropoff={self.dropoff})",
        )

    def _extend(
        self,
        seq1: str,
        seq2: str,
        si:   int,    # seed start in seq1
        sj:   int,    # seed start in seq2
        k:    int,    # seed length
    ) -> Tuple[str, str, float]:
        """
        Extend alignment outward from the seed in both directions.
        Greedy drop-off: abandon extension once score falls too far below peak.
        """
        m, n         = len(seq1), len(seq2)
        seed_score   = k * self.scoring.match

        # ── Extend RIGHT ─────────────────────────────────────
        right1, right2 = [], []
        r_score = seed_score
        r_best  = seed_score
        i, j    = si + k, sj + k

        while i < m and j < n:
            step    = self.scoring.score(seq1[i], seq2[j])
            r_score += step
            right1.append(seq1[i])
            right2.append(seq2[j])
            if r_score > r_best:
                r_best = r_score
            # DROP-OFF check — greedy stop criterion
            if r_best - r_score > self.dropoff:
                # Trim back to the best position
                excess = len(right1)
                trim   = max(0, excess - (excess - int(r_best - r_score)))
                right1 = right1[:trim]
                right2 = right2[:trim]
                break
            i += 1; j += 1

        # ── Extend LEFT ──────────────────────────────────────
        left1, left2 = [], []
        l_score = seed_score
        l_best  = seed_score
        i, j    = si - 1, sj - 1

        while i >= 0 and j >= 0:
            step    = self.scoring.score(seq1[i], seq2[j])
            l_score += step
            left1.append(seq1[i])
            left2.append(seq2[j])
            if l_score > l_best:
                l_best = l_score
            if l_best - l_score > self.dropoff:
                excess = len(left1)
                trim   = max(0, excess - int(l_best - l_score))
                left1  = left1[:trim]
                left2  = left2[:trim]
                break
            i -= 1; j -= 1

        left1.reverse(); left2.reverse()

        full1  = ''.join(left1) + seq1[si:si+k] + ''.join(right1)
        full2  = ''.join(left2) + seq2[sj:sj+k] + ''.join(right2)
        # HSP score = left extension best + right extension best − seed counted twice
        hsp    = l_best + r_best - seed_score

        return full1, full2, hsp
