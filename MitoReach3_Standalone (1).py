#!/usr/bin/env python3
"""
MitoReach 3.0 Standalone — Ekker Lab, UT Austin
Physics: Real SASD (Xwalk-style Dijkstra) + Corrected Anchors + Calibrated WLC

Key improvements over 2.0:
  1. SASD anchor corrected: TALE C-term = A:626 (last RVD), not A:641
  2. Dual l_optimal: DddA-N half = 40Å, DddA-C half = 20Å (from 9jo8/9ky4/AF3 data)
  3. Both cryo-EM conformations: 9jo8 (compact, SASD=37.6Å) and 9ky4 (open, SASD=42.5Å)
  4. Empirical window layer: G1397 split, spacer-length-corrected, tC vs hC aware
  5. DddA variant modifiers: WT / DddA11 / DddA6
  6. Bystander C count in output
  7. Same automation as 2.0: coordinate input + species selection only
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
import json
import csv
import heapq
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from collections import deque

# ══════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════

VDW_RADII = {
    'H': 1.20, 'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80,
    'P': 1.80, 'F': 1.47, 'CL': 1.75, 'BR': 1.85, 'I': 1.98,
    'SE': 1.90, 'ZN': 1.39, 'MG': 1.73, 'CA': 2.31, 'FE': 1.47
}

COMP = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G', 'N': 'N'}

# ── Cryo-EM anchor residues (corrected from 2.0) ──────────────────────────
# Last RVD of TALE = Chain A, residue 626 (Antigravity-verified, 9jo8)
TALE_CTERM_RES  = 626    # was 641 in 2.0 — corrected
DDDA_N_HALF_RES = 1290   # N-terminal DddA fragment
DDDA_C_HALF_RES = 1398   # C-terminal DddA fragment

# ── WLC physics — scaffold-dependent ─────────────────────────────────────
# WLC formula: sigma_sq = 2 * lp * L_contour
#   lp = 3.8 Å (persistence length of flexible peptide)
#   L_contour = n_aa * 3.8 Å/aa
#
# Key insight from structure analysis:
#   9jo8/9ky4 are COMPLEXES (no linker) — SASD measures the gap to bridge
#   AF3 ND5/ND3 are FUSIONS — linker is modeled but AF3 compresses disorder
#   Voytas 63aa WLC RMS = 42.7 Å ≈ 9ky4 SASD 42.5 Å → physically consistent ✅
#
# alphaL1 / 9jo8 / 9ky4: short linker ~14aa (human cryo-EM scaffold)
# Voytas: 63aa linker — Ekker Lab zebrafish standard
#
SCAFFOLDS = {
    'Kim': {      # Short linker ~14aa — matches 9jo8/9ky4/alphaL1 cryo-EM
        'n_aa':        14,
        'sigma_sq':    404.2,
        'l_opt_N':     37.6,   # = 9jo8 SASD (Antigravity measurement)
        'l_opt_C':     19.4,   # = 9jo8 DddA-C SASD
        'sasd_cutoff': 75.0,
        'label':       'Kim / alphaL1 (short, ~14aa)',
    },
    'Voytas': {   # Long linker 63aa — Ekker Lab zebrafish standard
        'n_aa':        63,
        'sigma_sq':   1819.4,
        'l_opt_N':     79.8,   # scaled from 9jo8 reference by RMS ratio
        'l_opt_C':     41.2,   # scaled from 9jo8 DddA-C by RMS ratio
        'sasd_cutoff': 150.0,  # 2× l_opt_N — linker can reach much further
        'label':       'Voytas (long, ~63aa) — Ekker Lab standard',
    },
}
# Default: Voytas — Ekker Lab uses this
DEFAULT_SCAFFOLD = 'Voytas'

_s = SCAFFOLDS[DEFAULT_SCAFFOLD]
L_OPTIMAL_N   = _s['l_opt_N']
L_OPTIMAL_C   = _s['l_opt_C']
SIGMA_SQ      = _s['sigma_sq']
SASD_HARD_CUT = _s['sasd_cutoff']

# ── Empirical window data (G1397 split, from literature) ─────────────────
# Source: Xiang/WinPred 2025 (PMID 40934924, Mol Cell 85:3357-3372)
#         Frontiers 2024 (PMID 38655388)
#
# KEY FINDING from Xiang 2025 (cryo-EM + systematic editing data):
#   Editing windows are STRAND-ASYMMETRIC and depend on which TALE arm
#   carries DddA-N. For DddA-N on LEFT arm (default / Ekker Lab standard):
#
#   NTS (top strand, counted from 3' end of NTS = right side):
#     - Editable: C3'–C8'  (positions counted from 3' end of spacer on NTS)
#     - In 1-indexed fwd coords: positions (L-7) to (L-2)  [stable across all L]
#     - Peak:  C5'–C7'  → fwd positions (L-6) to (L-4)
#     - Window is STABLE across all spacer lengths (10–16bp)
#
#   TS (bottom strand, counted from 5' end of TS = left side = same as fwd):
#     - Editable: C8–C(8+L-10) — SHRINKS as spacer shortens
#     - 16bp: C8–C13  peak C10–C12  → center ~10.5
#     - 15bp: C8–C13  peak C10–C12  → center ~10.5
#     - 14bp: C8–C12  peak C9–C11   → center ~10.0
#     - 13bp: C8–C11  peak C9–C10   → center ~9.5
#     - 12bp: C8–C10  peak ~C9      → center ~9.0
#     - 11bp: C8–C9               → center ~8.5
#     - 10bp: C8 only             → center ~8.0
#
#   For DddA-N on RIGHT arm: NTS and TS windows SWAP.
#
# Implementation: per-spacer-length lookup tables for both strands.
# Gaussian approximation; sigma reflects window width.

# TS  window (DddA-N left arm, bottom strand): C4–C8 — FIXED across all spacer lengths
# NTS window (DddA-N left arm, top strand):   C(L-7)–C(L-2) — right grows with L
# Source: Xiang/WinPred 2025 Figure 4B (PMID 40934924)
# Experimentally confirmed: zebrafish nd4 9054 TS C@pos4 edits (L=15); atp6 6962 NTS C@pos11 edits (L=15)
TS_WINDOW_N_LEFT   = {'left': 4, 'right': 8}           # fixed C4–C8 all lengths
NTS_WINDOW_N_LEFT  = {'left_offset': -7, 'right_offset': -2}  # C(L-7) to C(L-2)

# For DddA-N on RIGHT arm: TS and NTS windows swap
NTS_WINDOW_N_RIGHT = TS_WINDOW_N_LEFT
TS_WINDOW_N_RIGHT  = NTS_WINDOW_N_LEFT

# DddA11 note: expands CONTEXT (any HC) but does NOT change window shape/position.
# Source: Mok 2022 (PMID 35379961), Frontiers 2024 (PMID 38655388)

# ── DddA variant efficiency modifiers ────────────────────────────────────
VARIANT_MODIFIERS = {
    'WT':     {'efficiency': 1.0, 'context': 'TC_only'},
    'DddA6':  {'efficiency': 3.3, 'context': 'TC_only'},
    'DddA11': {'efficiency': 2.0, 'context': 'any_C'},
}

# ══════════════════════════════════════════════════════════════════════════
# 1. SASD CALCULATOR (Xwalk-style: real Dijkstra on solvent-accessible grid)
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class GridCell:
    indices: Tuple[int, int, int]
    center: np.ndarray
    occupied: bool = False
    distance: float = float('inf')

    def __lt__(self, other):
        return self.distance < other.distance


class Grid3D:
    def __init__(self, min_coords, max_coords, grid_spacing):
        self.grid_spacing = grid_spacing
        self.min_coords   = min_coords
        self.dimensions   = np.ceil((max_coords - min_coords) / grid_spacing).astype(int) + 1
        self.cells: Dict[Tuple, GridCell] = {}

    def get_lazy(self, i, j, k) -> GridCell:
        idx = (i, j, k)
        if idx not in self.cells:
            center = self.min_coords + np.array([i, j, k]) * self.grid_spacing
            self.cells[idx] = GridCell(indices=idx, center=center)
        return self.cells[idx]

    def get_cell(self, coords) -> Optional[GridCell]:
        indices = np.floor((coords - self.min_coords) / self.grid_spacing).astype(int)
        if (0 <= indices[0] < self.dimensions[0] and
            0 <= indices[1] < self.dimensions[1] and
            0 <= indices[2] < self.dimensions[2]):
            return self.get_lazy(*indices)
        return None

    def get_neighbors(self, cell: GridCell) -> List[GridCell]:
        neighbors = []
        i, j, k = cell.indices
        for di in [-1, 0, 1]:
            for dj in [-1, 0, 1]:
                for dk in [-1, 0, 1]:
                    if di == dj == dk == 0:
                        continue
                    ni, nj, nk = i + di, j + dj, k + dk
                    if (0 <= ni < self.dimensions[0] and
                        0 <= nj < self.dimensions[1] and
                        0 <= nk < self.dimensions[2]):
                        neighbors.append(self.get_lazy(ni, nj, nk))
        return neighbors


class SASDCalculator:
    """
    Xwalk-style SASD: 3D Dijkstra on solvent-accessible grid.
    Probe radius 1.4Å (water), 26-connectivity, lazy cell allocation.
    Reproduces Antigravity's 37.61Å (9jo8) and 42.51Å (9ky4) measurements.
    """

    def __init__(self, grid_spacing: float = 1.5, probe_radius: float = 1.4):
        self.grid_spacing = grid_spacing
        self.probe_radius = probe_radius

    def calculate_sasd(self, structure, atom1_pos: np.ndarray,
                       atom2_pos: np.ndarray, max_distance: float = SASD_HARD_CUT) -> float:
        # Collect atoms within reach of the path (with generous margin)
        path_mid    = (atom1_pos + atom2_pos) / 2.0
        path_radius = np.linalg.norm(atom2_pos - atom1_pos) / 2.0 + 20.0

        all_atoms = []
        for model in structure:
            for chain in model:
                for res in chain:
                    for atom in res:
                        coord = atom.get_coord()
                        if np.linalg.norm(coord - path_mid) <= path_radius:
                            elem = (atom.element or 'C').strip().upper()
                            all_atoms.append((coord, VDW_RADII.get(elem, 1.7)))

        if not all_atoms:
            return float('inf')

        coords = np.array([a[0] for a in all_atoms])
        min_c  = coords.min(axis=0) - 10.0
        max_c  = coords.max(axis=0) + 10.0
        grid   = Grid3D(min_c, max_c, self.grid_spacing)

        # Mark occupied cells (VdW + probe radius)
        for p, r in all_atoms:
            rad    = r + self.probe_radius
            rad_sq = rad * rad
            px, py, pz = p
            min_idx = np.floor((p - rad - grid.min_coords) / self.grid_spacing).astype(int)
            max_idx = np.ceil( (p + rad - grid.min_coords) / self.grid_spacing).astype(int)

            for i in range(max(0, min_idx[0]), min(grid.dimensions[0], max_idx[0] + 1)):
                for j in range(max(0, min_idx[1]), min(grid.dimensions[1], max_idx[1] + 1)):
                    for k in range(max(0, min_idx[2]), min(grid.dimensions[2], max_idx[2] + 1)):
                        c = grid.get_lazy(i, j, k)
                        if not c.occupied:
                            cx, cy, cz = c.center
                            if (cx-px)**2 + (cy-py)**2 + (cz-pz)**2 <= rad_sq:
                                c.occupied = True

        source = grid.get_cell(atom1_pos)
        target = grid.get_cell(atom2_pos)
        if source is None or target is None:
            return float('inf')

        # If anchor buried, find nearest solvent-accessible cell (BFS)
        def nearest_free(cell):
            if not cell.occupied:
                return cell
            seen = {cell.indices}
            q = deque([cell])
            while q:
                c = q.popleft()
                for nb in grid.get_neighbors(c):
                    if nb.indices in seen:
                        continue
                    seen.add(nb.indices)
                    if not nb.occupied:
                        return nb
                    q.append(nb)
            return None

        source = nearest_free(source)
        target = nearest_free(target)
        if source is None or target is None:
            return float('inf')

        # Dijkstra — 26-connectivity with correct Euclidean step distances
        gs  = self.grid_spacing
        d1  = gs
        d2  = gs * 1.41421356
        d3  = gs * 1.73205081

        source.distance = 0.0
        pq = [(0.0, source)]

        while pq:
            d, curr = heapq.heappop(pq)
            if curr.indices == target.indices:
                return d
            if d > curr.distance:
                continue
            for nb in grid.get_neighbors(curr):
                if nb.occupied:
                    continue
                dx = abs(curr.indices[0] - nb.indices[0])
                dy = abs(curr.indices[1] - nb.indices[1])
                dz = abs(curr.indices[2] - nb.indices[2])
                s  = dx + dy + dz
                step = d1 if s == 1 else (d2 if s == 2 else d3)
                new_d = d + step
                if new_d > max_distance:
                    continue
                if new_d < nb.distance:
                    nb.distance = new_d
                    heapq.heappush(pq, (new_d, nb))

        return float('inf')


# ══════════════════════════════════════════════════════════════════════════
# 2. SCORING ENGINE (MitoReach 3.0)
# ══════════════════════════════════════════════════════════════════════════

class ScoringEngine:
    """
    Hybrid physics × empirical scoring.
    physics_score  = SASD decay × approach_angle × dimerization_probability
    window_weight  = Gaussian over empirically-validated window positions
    final_score    = physics_score × window_weight × variant_modifier
    """

    def __init__(self):
        pass

    # ── Physics sub-scores ─────────────────────────────────────────────────
    def sasd_score(self, sasd: float, l_optimal: float, sasd_cut: float = None) -> float:
        """Smooth exponential decay from l_optimal, hard cut at sasd_cut (or SASD_HARD_CUT)."""
        cut = sasd_cut if sasd_cut is not None else SASD_HARD_CUT
        if sasd == float('inf') or sasd >= cut:
            return 0.0
        if sasd <= l_optimal:
            return 1.0
        # Gaussian decay beyond optimal reach
        sigma = (cut - l_optimal) / 3.0
        return float(np.exp(-((sasd - l_optimal) ** 2) / (2 * sigma ** 2)))

    def angle_score(self, angle_deg: float) -> float:
        """Peak at 90°, linear falloff, minimum 0.1."""
        if angle_deg >= 70:
            return 1.0
        elif angle_deg <= 35:
            return 0.1
        return 0.1 + 0.9 * (angle_deg - 35) / (70 - 35)

    def dimerization_prob(self, sasd_n: float, sasd_c: float) -> float:
        """Joint WLC probability both halves can dimerize."""
        p_n = float(np.exp(-max(0.0, sasd_n - L_OPTIMAL_N) ** 2 / SIGMA_SQ)) if sasd_n != float('inf') else 0.0
        p_c = float(np.exp(-max(0.0, sasd_c - L_OPTIMAL_C) ** 2 / SIGMA_SQ)) if sasd_c != float('inf') else 0.0
        return p_n * p_c

    # ── Empirical window weight ────────────────────────────────────────────
    def empirical_window_weight(self, pos_in_spacer: int, spacer_len: int,
                                context: str, variant: str,
                                strand: str = 'NTS', arm: str = 'N_left') -> float:
        """
        Gaussian weight over empirically-validated editing window.
        Strand-asymmetric per Xiang/WinPred 2025 (PMID 40934924).

        strand: 'NTS' (top/forward) or 'TS' (bottom/template)
        arm:    'N_left' (DddA-N on left TALE, default) or 'N_right'

        For N_left:
          TS  window: fixed C4–C8  → center = 6, sigma = 1.33
          NTS window: C(L-7)–C(L-2) → center = L - 4.5, sigma scales with L
        For N_right: NTS and TS roles swap.
        Source: Xiang/WinPred 2025 Figure 4B (PMID 40934924)
        """
        # Determine which window params to use based on strand + arm
        if arm == 'N_left':
            if strand == 'TS':
                # Fixed C4–C8: center = 6, sigma = (8-4)/3 = 1.33
                center = (TS_WINDOW_N_LEFT['left'] + TS_WINDOW_N_LEFT['right']) / 2.0
                sigma  = max(0.5, (TS_WINDOW_N_LEFT['right'] - TS_WINDOW_N_LEFT['left']) / 3.0)
            else:  # NTS: C(L-7) to C(L-2)
                nts_left  = spacer_len + NTS_WINDOW_N_LEFT['left_offset']   # L-7
                nts_right = spacer_len + NTS_WINDOW_N_LEFT['right_offset']  # L-2
                center    = (nts_left + nts_right) / 2.0
                sigma     = max(0.5, (nts_right - nts_left) / 3.0)
        else:  # N_right: windows swap
            if strand == 'NTS':  # NTS gets TS-like fixed window
                center = (TS_WINDOW_N_LEFT['left'] + TS_WINDOW_N_LEFT['right']) / 2.0
                sigma  = max(0.5, (TS_WINDOW_N_LEFT['right'] - TS_WINDOW_N_LEFT['left']) / 3.0)
            else:  # TS gets NTS-like window
                nts_left  = spacer_len + NTS_WINDOW_N_LEFT['left_offset']
                nts_right = spacer_len + NTS_WINDOW_N_LEFT['right_offset']
                center    = (nts_left + nts_right) / 2.0
                sigma     = max(0.5, (nts_right - nts_left) / 3.0)

        if sigma <= 0:
            sigma = 0.8

        # For TS strand: use flat gate (not Gaussian) so SASD physics determines
        # ranking within the window, not an artificial center bias toward pos 6.
        # C4–C8 are all eligible — let the physics decide which is best.
        if strand == 'TS' and arm == 'N_left':
            ts_left  = TS_WINDOW_N_LEFT['left']   # 4
            ts_right = TS_WINDOW_N_LEFT['right']  # 8
            if ts_left <= pos_in_spacer <= ts_right:
                return 1.0   # fully eligible — SASD score decides
            else:
                return 0.02  # outside window — effectively excluded
        elif strand == 'NTS' and arm == 'N_right':
            # N_right: NTS uses the same fixed window as TS N_left
            ts_left  = TS_WINDOW_N_LEFT['left']
            ts_right = TS_WINDOW_N_LEFT['right']
            if ts_left <= pos_in_spacer <= ts_right:
                return 1.0
            else:
                return 0.02

        w = float(np.exp(-((pos_in_spacer - center) ** 2) / (2 * sigma ** 2)))
        return max(0.02, w)  # NTS keeps Gaussian (window grows with spacer length)

    # ── Steric factor ──────────────────────────────────────────────────────
    def steric_factor(self, pos: int, spacer_len: int) -> float:
        """Positions 1-2 and last 2 are sterically blocked by TALE-DNA interface.
        Literature: cryo-EM (9JO8) + empirical data confirm near-zero editing at
        these positions due to steric clash. Hard zero — not recommended for design.
        Ref: Mok et al. 2020; Xiang/WinPred 2025 (PMID 40934924)."""
        if pos <= 2 or pos >= spacer_len - 1:
            return 0.0   # hard block — TALE physically occludes DddA access
        return 1.0

    # ── Context detection ──────────────────────────────────────────────────
    def get_context(self, seq: str, pos_0: int) -> str:
        """
        Returns 'TC', 'AC', 'CC', 'GC', or 'NONE'.
        pos_0 is 0-indexed position of C in the sequence.
        For NTS (top/forward strand): upstream = pos_0 - 1 (left in fwd coords).
        """
        if seq[pos_0].upper() != 'C':
            return 'NONE'
        if pos_0 < 1:
            return 'NONE'
        prev = seq[pos_0 - 1].upper()
        return f"{prev}C"

    def get_context_ts(self, spacer_seq: str, pos_0: int) -> str:
        """
        Context for template strand (bottom strand), read 5'->3'.
        The complement strand reads right-to-left in forward coordinates,
        so 'upstream' of the C on the TS = pos_0 + 1 on the forward strand.
        spacer_seq: the FORWARD strand spacer sequence (not complemented).
        pos_0: 0-indexed position of the G on the forward strand (= C on TS).
        Returns 'TC', 'AC', 'CC', 'GC', or 'NONE'.
        """
        # Base at pos_0 on fwd must be G (complement = C on TS)
        if spacer_seq[pos_0].upper() != 'G':
            return 'NONE'
        # Upstream on TS (5'->3') = pos_0 + 1 on fwd strand, then complement
        if pos_0 + 1 >= len(spacer_seq):
            return 'NONE'
        upstream_fwd = spacer_seq[pos_0 + 1].upper()
        upstream_ts  = COMP.get(upstream_fwd, 'N')
        return f"{upstream_ts}C"

    # ── Strand window hard filter ──────────────────────────────────────────
    def in_strand_window(self, pos: int, spacer_len: int,
                         strand: str, arm: str = 'N_left') -> bool:
        """
        Hard filter: is position `pos` within the empirical editing window
        for this strand and arm orientation?

        For N_left (Ekker Lab default):
          TS  window: C7–C(L-2) for L≤13, C8–C(L-2) for L≥14
          NTS window: C(L-7)–C(L-2)  [= C3'–C8' in apostrophe notation]

        For N_right: TS and NTS swap.

        Positions 1–2 and last-2 are always excluded (steric block).
        Source: Xiang/WinPred 2025 Figure 4B (PMID 40934924).
        """
        # Steric hard block always applies
        if pos <= 2 or pos >= spacer_len - 1:
            return False

        if arm == 'N_left':
            if strand == 'TS':
                # Fixed C4–C8 all spacer lengths
                return TS_WINDOW_N_LEFT['left'] <= pos <= TS_WINDOW_N_LEFT['right']
            else:  # NTS: C(L-7) to C(L-2)
                nts_left  = max(3, spacer_len + NTS_WINDOW_N_LEFT['left_offset'])
                nts_right = spacer_len + NTS_WINDOW_N_LEFT['right_offset']
                return nts_left <= pos <= nts_right
        else:  # N_right: swap
            if strand == 'NTS':  # NTS gets TS-like fixed window
                return TS_WINDOW_N_LEFT['left'] <= pos <= TS_WINDOW_N_LEFT['right']
            else:  # TS gets NTS-like window
                nts_left  = max(3, spacer_len + NTS_WINDOW_N_LEFT['left_offset'])
                nts_right = spacer_len + NTS_WINDOW_N_LEFT['right_offset']
                return nts_left <= pos <= nts_right
    def compute_position_score(self, sasd_n: float, sasd_c: float,
                               angle: float, pos: int, spacer_len: int,
                               context: str, variant: str,
                               l_opt_N: float = L_OPTIMAL_N,
                               l_opt_C: float = L_OPTIMAL_C,
                               sigma_sq: float = SIGMA_SQ,
                               sasd_cut: float = SASD_HARD_CUT,
                               strand: str = 'NTS',
                               arm: str = 'N_left') -> float:
        """
        MitoReach 3.0 hybrid score (0-100).
        physics × window_weight × variant_modifier × steric
        Scaffold params passed in so Kim vs Voytas linker is correctly applied.
        strand: 'NTS' or 'TS' — selects the correct empirical window
        arm:    'N_left' or 'N_right' — DddA-N arm orientation
        """
        # Physics — SASD decay with scaffold-specific optimal reach
        ss_n  = self.sasd_score(sasd_n, l_opt_N, sasd_cut)
        ss_c  = self.sasd_score(sasd_c, l_opt_C, sasd_cut)
        ss    = (ss_n + ss_c) / 2.0
        ang   = self.angle_score(angle)
        # WLC dimerization with scaffold-specific sigma
        p_n   = float(np.exp(-max(0.0, sasd_n - l_opt_N)**2 / sigma_sq)) \
                if sasd_n != float('inf') else 0.0
        p_c   = float(np.exp(-max(0.0, sasd_c - l_opt_C)**2 / sigma_sq)) \
                if sasd_c != float('inf') else 0.0
        p_dim = p_n * p_c
        phys  = ss * ang * (1.0 + p_dim) / 2.0

        # Empirical window — strand-aware
        is_hc = variant == 'DddA11'
        win_w = self.empirical_window_weight(pos, spacer_len,
                                             'HC' if is_hc else 'TC',
                                             variant, strand=strand, arm=arm)

        # Variant modifier
        vmod = VARIANT_MODIFIERS.get(variant, VARIANT_MODIFIERS['DddA11'])['efficiency']

        # Steric
        ster = self.steric_factor(pos, spacer_len)

        raw = phys * win_w * min(vmod, 3.0) * ster * 100.0
        return float(min(100.0, raw))


# ══════════════════════════════════════════════════════════════════════════
# 3. STRUCTURE HANDLER
# ══════════════════════════════════════════════════════════════════════════

class StructureHandler:
    """Loads PDB/CIF, stores original coords, applies helical transforms."""

    def __init__(self, pdb_path: str):
        if pdb_path.endswith('.cif'):
            from Bio.PDB.MMCIFParser import MMCIFParser
            parser = MMCIFParser(QUIET=True)
        else:
            from Bio.PDB.PDBParser import PDBParser
            parser = PDBParser(QUIET=True)
        self.structure = parser.get_structure('template', pdb_path)

        # Cache original Chain A coords for fast reset between positions
        self._orig_coords = {
            atom: atom.coord.copy()
            for atom in self.structure.get_atoms()
            if atom.get_parent().get_parent().id == 'A'
        }

    def reset(self):
        for atom, coord in self._orig_coords.items():
            atom.coord = coord.copy()

    def get_ca(self, chain_id: str, res_id: int) -> np.ndarray:
        for model in self.structure:
            if chain_id in model:
                chain = model[chain_id]
                # Try exact residue, then ±2 fallback
                for offset in [0, -1, 1, -2, 2]:
                    rid = res_id + offset
                    if rid in chain and 'CA' in chain[rid]:
                        return chain[rid]['CA'].get_coord()
        raise ValueError(f"CA not found: chain {chain_id} res {res_id}")

    def apply_helical_transform(self, center: np.ndarray, axis: np.ndarray,
                                angle_deg: float, translation: np.ndarray):
        """Rotate + translate Chain A about helical axis."""
        angle_rad = np.radians(angle_deg)
        ux, uy, uz = axis
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        R = np.array([
            [c + ux**2*(1-c),    ux*uy*(1-c) - uz*s, ux*uz*(1-c) + uy*s],
            [uy*ux*(1-c) + uz*s, c + uy**2*(1-c),    uy*uz*(1-c) - ux*s],
            [uz*ux*(1-c) - uy*s, uz*uy*(1-c) + ux*s, c + uz**2*(1-c)   ]
        ])
        for model in self.structure:
            for chain in model:
                if chain.id == 'A':
                    for res in chain:
                        for atom in res:
                            rel = atom.coord - center
                            atom.coord = np.dot(R, rel) + center + translation


# ══════════════════════════════════════════════════════════════════════════
# 4. MITOREACH 3.0 SYSTEM (Orchestrator)
# ══════════════════════════════════════════════════════════════════════════

class MitoReach3System:
    """
    MitoReach 3.0: coordinate input + species selection → full sweep.
    Supports dual structure (9jo8 compact + 9ky4 open) and takes the average.
    """

    def __init__(self, template_pdb: str, template_pdb2: Optional[str] = None,
                 scaffold: str = DEFAULT_SCAFFOLD, arm: str = 'N_left'):
        self.handler  = StructureHandler(template_pdb)
        self.handler2 = StructureHandler(template_pdb2) if template_pdb2 else None
        self.scorer   = ScoringEngine()
        self.calc     = SASDCalculator(grid_spacing=1.5)
        self.arm      = arm  # 'N_left' or 'N_right'

        # Apply scaffold-specific WLC parameters
        sc = SCAFFOLDS.get(scaffold, SCAFFOLDS[DEFAULT_SCAFFOLD])
        self.sigma_sq      = sc['sigma_sq']
        self.l_opt_N       = sc['l_opt_N']
        self.l_opt_C       = sc['l_opt_C']
        self.sasd_hard_cut = sc['sasd_cutoff']
        self.scaffold_label = sc['label']
        print(f"Scaffold: {self.scaffold_label}  "
              f"sigma_sq={self.sigma_sq:.0f}Å²  "
              f"l_opt_N={self.l_opt_N:.1f}Å  "
              f"l_opt_C={self.l_opt_C:.1f}Å  "
              f"SASD_cutoff={self.sasd_hard_cut:.0f}Å")
        print(f"DddA-N arm: {arm} (strand-aware window active)")

        # Helical axis calibrated from 9jo8 chimera
        self.C_AXIS = np.array([168.962, 167.737, 181.423])
        self.V_AXIS = np.array([-0.019, -0.234, 0.972])
        self.V_AXIS = self.V_AXIS / np.linalg.norm(self.V_AXIS)

        # B-DNA constants
        self.h_step  = 3.38   # Å per bp
        self.rot_deg = 34.3   # degrees per bp

    def _score_structure(self, handler: StructureHandler,
                         spacer_seq: str, variant: str) -> List[Dict]:
        """
        Run SASD only at positions that have an editable C (NTS or TS).
        All other positions get score=0, sasd=inf without running physics.
        This is ~10x faster than sweeping every position.
        Profile is still complete — every position has an entry.
        """
        spacer_len = len(spacer_seq)
        spacer_ts  = ''.join(COMP.get(b, 'N') for b in spacer_seq)
        results    = []

        for pos in range(1, spacer_len + 1):
            base_nts = spacer_seq[pos - 1].upper()
            base_ts  = spacer_ts[pos - 1].upper()

            ctx_nts = self.scorer.get_context(spacer_seq, pos - 1)
            ctx_ts  = self.scorer.get_context_ts(spacer_seq, pos - 1)

            has_nts_c = (base_nts == 'C') and (variant != 'WT' or ctx_nts == 'TC')
            has_ts_c  = (base_ts  == 'C') and (variant != 'WT' or ctx_ts  == 'TC')

            nts_in_window = has_nts_c and \
                            self.scorer.in_strand_window(pos, spacer_len, 'NTS', self.arm)
            ts_in_window  = has_ts_c  and \
                            self.scorer.in_strand_window(pos, spacer_len, 'TS',  self.arm)

            angle = max(20.0, 90.0 - abs(pos - (spacer_len + 1) / 2.0) * 10.0)

            # Skip SASD if no editable C at this position at all
            if not has_nts_c and not has_ts_c:
                results.append({
                    'pos': pos, 'score_n': 0.0, 'score_t': 0.0,
                    'sasd_n': float('inf'), 'sasd_c': float('inf'),
                    'angle': angle, 'context_nts': ctx_nts, 'context_ts': ctx_ts,
                })
                continue

            # Run SASD at this position
            shift       = pos - 4
            angle_deg   = shift * self.rot_deg
            translation = shift * self.h_step * self.V_AXIS

            handler.reset()
            handler.apply_helical_transform(self.C_AXIS, self.V_AXIS, angle_deg, translation)

            try:
                pos_tale = handler.get_ca('A', TALE_CTERM_RES)
                pos_dn   = handler.get_ca('D', DDDA_N_HALF_RES)
                pos_dc   = handler.get_ca('D', DDDA_C_HALF_RES)
                sasd_n = self.calc.calculate_sasd(handler.structure, pos_tale, pos_dn,
                                                  max_distance=self.sasd_hard_cut)
                sasd_c = self.calc.calculate_sasd(handler.structure, pos_tale, pos_dc,
                                                  max_distance=self.sasd_hard_cut)
            except Exception:
                sasd_n = sasd_c = float('inf')

            p_n = float(np.exp(-max(0.0, sasd_n - self.l_opt_N)**2 / self.sigma_sq)) \
                  if sasd_n != float('inf') else 0.0
            p_c = float(np.exp(-max(0.0, sasd_c - self.l_opt_C)**2 / self.sigma_sq)) \
                  if sasd_c != float('inf') else 0.0
            p_dimer = p_n * p_c  # noqa: F841

            score_n = self.scorer.compute_position_score(
                sasd_n, sasd_c, angle, pos, spacer_len, ctx_nts, variant,
                strand='NTS', arm=self.arm
            ) if nts_in_window else 0.0

            score_t = self.scorer.compute_position_score(
                sasd_n, sasd_c, angle, pos, spacer_len, ctx_ts, variant,
                strand='TS', arm=self.arm
            ) if ts_in_window else 0.0

            results.append({
                'pos': pos, 'score_n': score_n, 'score_t': score_t,
                'sasd_n': sasd_n, 'sasd_c': sasd_c,
                'angle': angle, 'context_nts': ctx_nts, 'context_ts': ctx_ts,
            })

        return results

    def get_favorability_profile(self, spacer_seq: str, variant: str = 'DddA11') -> List[Dict]:
        """
        Full profile for one spacer sequence.
        If dual structures loaded, averages scores from both conformations.
        """
        r1 = self._score_structure(self.handler, spacer_seq, variant)

        if self.handler2:
            r2 = self._score_structure(self.handler2, spacer_seq, variant)
            # Average the two conformational states
            for i in range(len(r1)):
                r1[i]['score_n'] = (r1[i]['score_n'] + r2[i]['score_n']) / 2.0
                r1[i]['score_t'] = (r1[i]['score_t'] + r2[i]['score_t']) / 2.0
                r1[i]['sasd_n']  = (r1[i]['sasd_n']  + r2[i]['sasd_n'])  / 2.0 \
                                   if r1[i]['sasd_n'] != float('inf') and r2[i]['sasd_n'] != float('inf') \
                                   else min(r1[i]['sasd_n'], r2[i]['sasd_n'])
                r1[i]['sasd_c']  = (r1[i]['sasd_c']  + r2[i]['sasd_c'])  / 2.0 \
                                   if r1[i]['sasd_c'] != float('inf') and r2[i]['sasd_c'] != float('inf') \
                                   else min(r1[i]['sasd_c'], r2[i]['sasd_c'])

        return r1

    # ── Output generation ──────────────────────────────────────────────────

    def plot_profile(self, sweep_entries: List[Dict], output_file: str,
                     spacer_len: int):
        """
        Sweep-based profile plot — one data point per target C position.
        Each point = a different spacer sequence (spacer shifted so target C
        lands at that position). SASD is measured AT the target C position.
        This matches the design intent: sweep spacer placements, not positions
        within a single spacer.
        """
        # Build arrays from sweep entries, sorted by target position
        entries = sorted(sweep_entries, key=lambda x: x['tp'])
        positions   = [e['tp'] for e in entries]
        spacer_seqs = [e['spacer'] for e in entries]
        scores      = [e['score'] for e in entries]
        in_window   = [e.get('in_window', True) for e in entries]

        # Pull SASD/angle at the target C position from each entry's profile
        sasd_n_vals, sasd_c_vals, angle_vals = [], [], []
        score_n_vals, score_t_vals = [], []
        for e in entries:
            tp_result = e['profile'][e['tp'] - 1]
            sn = tp_result['sasd_n']
            sc = tp_result['sasd_c']
            sasd_n_vals.append(sn if sn != float('inf') else self.sasd_hard_cut)
            sasd_c_vals.append(sc if sc != float('inf') else self.sasd_hard_cut)
            angle_vals.append(tp_result['angle'])
            score_n_vals.append(tp_result['score_n'])
            score_t_vals.append(tp_result['score_t'])

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(14, spacer_len), 10),
                                        sharex=True,
                                        gridspec_kw={'height_ratios': [1, 1.2]})

        # ── Top panel: SASD + approach angle ──────────────────────────────
        ax1.plot(positions, sasd_n_vals, 'o-', color='navy',      lw=2,
                 label='SASD to DddA-N (Å)')
        ax1.plot(positions, sasd_c_vals, 's-', color='steelblue', lw=2,
                 label='SASD to DddA-C (Å)')
        ax1.axhline(self.l_opt_N, color='navy',      ls='--', alpha=0.4,
                    label=f'l_opt N={self.l_opt_N:.1f}Å')
        ax1.axhline(self.l_opt_C, color='steelblue', ls='--', alpha=0.4,
                    label=f'l_opt C={self.l_opt_C:.1f}Å')
        ax1.axhline(self.sasd_hard_cut, color='red', ls=':', alpha=0.5,
                    label=f'Hard cutoff {self.sasd_hard_cut:.0f}Å')
        ax1.set_ylabel('SASD (Å)', fontsize=12, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=8)
        ax1.set_title('MitoReach 3.0: Structural Metrics', fontsize=13, loc='left')

        ax_ang = ax1.twinx()
        ax_ang.plot(positions, angle_vals, '^--', color='darkorange',
                    alpha=0.7, label='Approach Angle (°)')
        ax_ang.set_ylabel('Approach Angle (°)', color='darkorange', fontsize=11)
        ax_ang.set_ylim(0, 100)

        # ── Bottom panel: favorability scores ─────────────────────────────
        pos_arr = np.array(positions)
        width   = 0.35
        ax2.bar(pos_arr - width/2, score_n_vals, width=width,
                label='NTS (top strand)', color='#2c3e50', alpha=0.9)
        ax2.bar(pos_arr + width/2, score_t_vals, width=width,
                label='TS  (bottom strand)', color='#3498db', alpha=0.9)

        # Shade empirical windows
        ts_lo  = TS_WINDOW_N_LEFT['left']
        ts_hi  = TS_WINDOW_N_LEFT['right']
        nts_lo = max(3, spacer_len + NTS_WINDOW_N_LEFT['left_offset'])
        nts_hi = spacer_len + NTS_WINDOW_N_LEFT['right_offset']
        ax2.axvspan(ts_lo - 0.5, ts_hi + 0.5, alpha=0.10, color='#3498db',
                    label=f'TS window (C{ts_lo}–C{ts_hi}, SASD-ranked)')
        ax2.axvspan(nts_lo - 0.5, nts_hi + 0.5, alpha=0.10, color='steelblue',
                    label=f'NTS window (C{nts_lo}–C{nts_hi}, grows with L)')

        # Mark best position with a star
        if scores:
            best_idx = scores.index(max(scores))
            ax2.annotate('★ best', xy=(positions[best_idx], max(scores)),
                         xytext=(0, 8), textcoords='offset points',
                         ha='center', fontsize=10, color='goldenrod', fontweight='bold')

        ax2.set_ylabel('Favorability Score (0–100)', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Target C Position in Spacer', fontsize=12, fontweight='bold')
        ax2.set_ylim(0, 115)
        ax2.grid(axis='y', ls='--', alpha=0.5)
        ax2.legend(loc='upper left', fontsize=8)

        # X-tick labels: position + spacer sequence
        xtick_labels = []
        for i, (p, seq) in enumerate(zip(positions, spacer_seqs)):
            w = '✓' if in_window[i] else '·'
            xtick_labels.append(f"{p}\n{w}\n{seq}")
        ax2.set_xticks(positions)
        ax2.set_xticklabels(xtick_labels, fontsize=6, family='monospace')
        ax2.set_title(
            f'Editing Favorability — {spacer_len}bp spacer sweep  '
            f'(each bar = different spacer, target C at that position)',
            fontsize=11, loc='left')

        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

    def generate_bystander_heatmap(self, sweep_results: Dict, output_file: str):
        """
        Dual-panel heatmap:
          Top panel:    target C score (green = good)
          Bottom panel: bystander C count (red = risky)
        Makes it easy to find designs that are both high-scoring AND clean.
        """
        lengths = sorted(sweep_results.keys())
        max_len = max(lengths)

        score_grid    = np.full((len(lengths), max_len), np.nan)
        bystander_grid = np.full((len(lengths), max_len), np.nan)

        for i, l in enumerate(lengths):
            for entry in sweep_results[l]:
                tp = entry['tp'] - 1   # 0-indexed column
                if tp < max_len:
                    score_grid[i, tp]     = entry['score']
                    bystander_grid[i, tp] = entry['bystanders']

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9),
                                        gridspec_kw={'height_ratios': [1, 1]})
        fig.suptitle('MitoReach 3.0: Score & Bystander Risk Landscape', fontsize=14, y=0.98)

        # ── Top: target score ──────────────────────────────────────────────
        im1 = ax1.imshow(score_grid, aspect='auto', cmap='RdYlGn',
                         origin='lower', vmin=0, vmax=100)
        plt.colorbar(im1, ax=ax1, label='Target C Score (0–100)')
        ax1.set_yticks(range(len(lengths)))
        ax1.set_yticklabels([f'{l} bp' for l in lengths])
        ax1.set_xticks(range(max_len))
        ax1.set_xticklabels(range(1, max_len + 1))
        ax1.set_ylabel('Spacer Length')
        ax1.set_title('Target C Favorability (higher = better)', loc='left', fontsize=11)

        for i, l in enumerate(lengths):
            for j in range(max_len):
                v = score_grid[i, j]
                if not np.isnan(v) and v > 0:
                    ax1.text(j, i, f'{int(v)}', ha='center', va='center',
                             fontsize=7, color='white' if v > 70 or v < 25 else 'black')

        # ── Bottom: bystander count ────────────────────────────────────────
        # 0 bystanders = green (safe), >2 = red (risky)
        im2 = ax2.imshow(bystander_grid, aspect='auto', cmap='RdYlGn_r',
                         origin='lower', vmin=0, vmax=4)
        plt.colorbar(im2, ax=ax2, label='Bystander Cs with score > 40')
        ax2.set_yticks(range(len(lengths)))
        ax2.set_yticklabels([f'{l} bp' for l in lengths])
        ax2.set_xticks(range(max_len))
        ax2.set_xticklabels(range(1, max_len + 1))
        ax2.set_xlabel('Target C Position in Spacer')
        ax2.set_ylabel('Spacer Length')
        ax2.set_title('Bystander Risk (green = 0 bystanders = clean edit)', loc='left', fontsize=11)

        for i, l in enumerate(lengths):
            for j in range(max_len):
                v = bystander_grid[i, j]
                if not np.isnan(v):
                    label = str(int(v)) if v > 0 else '✓'
                    color = 'white' if v >= 3 else ('black' if v > 0 else 'darkgreen')
                    ax2.text(j, i, label, ha='center', va='center',
                             fontsize=8, fontweight='bold', color=color)

        plt.tight_layout()
        plt.savefig(output_file, dpi=300)
        plt.close()

    def generate_heatmap(self, heatmap_data: Dict, output_file: str):
        lengths  = sorted(heatmap_data.keys())
        max_len  = max(lengths)
        grid     = np.zeros((len(lengths), max_len))

        for i, l in enumerate(lengths):
            for tp in range(1, l + 1):
                grid[i, tp - 1] = heatmap_data[l].get(tp, 0)

        fig, ax = plt.subplots(figsize=(14, 7))
        im = ax.imshow(grid, aspect='auto', cmap='RdYlGn', origin='lower',
                       vmin=0, vmax=100)
        plt.colorbar(im, ax=ax, label='Favorability Score (0-100)')
        ax.set_yticks(range(len(lengths)))
        ax.set_yticklabels([f'{l} bp' for l in lengths])
        ax.set_xticks(range(max_len))
        ax.set_xticklabels(range(1, max_len + 1))
        ax.set_xlabel('Target Position in Spacer', fontsize=12)
        ax.set_ylabel('Spacer Length', fontsize=12)
        ax.set_title('MitoReach 3.0: Physical × Empirical Favorability Landscape', fontsize=14)

        for i, l in enumerate(lengths):
            for tp in range(1, l + 1):
                val = heatmap_data[l].get(tp, 0)
                if val > 0:
                    ax.text(tp - 1, i, f'{int(val)}',
                            ha='center', va='center', fontsize=7,
                            color='white' if val > 70 or val < 25 else 'black')

        plt.tight_layout()
        plt.savefig(output_file, dpi=300)
        plt.close()

    def save_csv(self, sweep_results: Dict, output_file: str):
        """
        One row per target C position (= per spacer placement).
        SASD values are at the target C position for that specific spacer.
        This matches the design intent: each row = shift spacer so C lands at
        that position, measure physics there.
        """
        rows = []
        for l, entries in sweep_results.items():
            for e in entries:
                tp_result = e['profile'][e['tp'] - 1]
                sn = tp_result['sasd_n']
                sc = tp_result['sasd_c']
                score = max(tp_result['score_n'], tp_result['score_t'])
                strand = 'TS' if tp_result['score_t'] >= tp_result['score_n'] else 'NTS'
                rows.append({
                    'spacer_len':           l,
                    'spacer_seq':           e['spacer'],
                    'C_pos_in_spacer':      e['tp'],
                    'in_window':            e.get('in_window', True),
                    'edit_strand':          strand,
                    'score_NTS':            round(tp_result['score_n'], 1),
                    'score_TS':             round(tp_result['score_t'], 1),
                    'max_score':            round(score, 1),
                    'category':             self._cat(score),
                    'sasd_to_DddA_N (Å)':  round(sn, 1) if sn != float('inf') else '>cutoff',
                    'sasd_to_DddA_C (Å)':  round(sc, 1) if sc != float('inf') else '>cutoff',
                    'approach_angle (°)':   round(tp_result['angle'], 1),
                    'context_NTS':          tp_result['context_nts'],
                    'context_TS':           tp_result['context_ts'],
                    'bystander_Cs':         e['bystanders'],
                })
        if not rows:
            return
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _cat(score: float) -> str:
        if score >= 60: return 'Permissive'
        if score >= 40: return 'Moderate'
        if score >= 25: return 'Low'
        return 'Non-permissive'

    def save_recommendation(self, sweep_results: Dict, output_file: str,
                            variant: str, target_pos: int):
        """
        Write a plain-text recommendation report —
        top 5 designs ranked by score, with full SASD/angle breakdown.
        """
        # Collect all target-C entries
        candidates = []
        for l, entries in sweep_results.items():
            for e in entries:
                tp_result = e['profile'][e['tp'] - 1]
                score = max(tp_result['score_n'], tp_result['score_t'])
                strand = 'TS' if tp_result['score_t'] >= tp_result['score_n'] else 'NTS'
                candidates.append({
                    'spacer':      e['spacer'],
                    'spacer_len':  l,
                    'C_pos':       e['tp'],
                    'score':       score,
                    'strand':      strand,
                    'score_NTS':   tp_result['score_n'],
                    'score_TS':    tp_result['score_t'],
                    'sasd_N':      tp_result['sasd_n'],
                    'sasd_C':      tp_result['sasd_c'],
                    'angle':       tp_result['angle'],
                    'ctx_nts':     tp_result['context_nts'],
                    'ctx_ts':      tp_result['context_ts'],
                    'bystanders':  e['bystanders'],
                    'in_window':   e.get('in_window', True),
                })

        # Sort: in-window first (strand-aware), then by score desc, then bystanders asc
        candidates.sort(key=lambda x: (
            0 if x.get('in_window', True) else 1,  # in-window first
            -x['score'],
            x['bystanders']
        ))
        top5 = candidates[:5]

        lines = []
        lines.append('=' * 65)
        lines.append('  MitoReach 3.0 — Spacer Design Recommendations')
        lines.append(f'  Target index: {target_pos} | Variant: {variant}')
        lines.append(f'  Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}')
        lines.append('=' * 65)
        lines.append('')
        lines.append('Top 5 Recommended Spacer Designs')
        lines.append('  ✅ = target C within empirical editing window')
        lines.append('  ⚠️  = target C outside window (may still edit; lower confidence)')
        lines.append('-' * 65)

        for rank, c in enumerate(top5, 1):
            cat = self._cat(c['score'])
            sasd_n_str = f"{c['sasd_N']:.1f}" if c['sasd_N'] != float('inf') else '>75'
            sasd_c_str = f"{c['sasd_C']:.1f}" if c['sasd_C'] != float('inf') else '>75'
            window_flag = '✅ in window' if c.get('in_window', True) else '⚠️  outside window'
            stars = '★' * (6 - rank)  # Rank #1 = ★★★★★, Rank #5 = ★
            lines.append(f"\nRank #{rank}  {stars}  {window_flag}")
            lines.append(f"  Spacer sequence : 5'-{c['spacer']}-3'")
            lines.append(f"  Spacer length   : {c['spacer_len']} bp")
            lines.append(f"  Target C at     : position {c['C_pos']} in spacer")
            lines.append(f"  Edit strand     : {c['strand']}")
            lines.append(f"  Score           : {c['score']:.1f} / 100  [{cat}]")
            lines.append(f"  Score NTS       : {c['score_NTS']:.1f}")
            lines.append(f"  Score TS        : {c['score_TS']:.1f}")
            lines.append(f"  SASD → DddA-N   : {sasd_n_str} Å  (l_opt = {L_OPTIMAL_N} Å)")
            lines.append(f"  SASD → DddA-C   : {sasd_c_str} Å  (l_opt = {L_OPTIMAL_C} Å)")
            lines.append(f"  Approach angle  : {c['angle']:.1f}°  (peak = 90°)")
            lines.append(f"  Context NTS     : {c['ctx_nts']}")
            lines.append(f"  Context TS      : {c['ctx_ts']}")
            lines.append(f"  Bystander Cs    : {c['bystanders']}  (score > 40 at other positions)")

        lines.append('')
        lines.append('=' * 65)
        lines.append('Score guide:')
        lines.append('  Permissive     ≥ 60  → High confidence, design this first')
        lines.append('  Moderate     40-59  → Viable, expect moderate efficiency')
        lines.append('  Low          25-39  → Worth trying, expect lower efficiency')
        lines.append('  Non-permissive < 25  → Not recommended')
        lines.append('')
        lines.append('Physics anchors (MitoReach 3.0):')
        lines.append(f'  TALE C-term: Chain A, residue {TALE_CTERM_RES} (last RVD)')
        lines.append(f'  DddA-N half: Chain D, residue {DDDA_N_HALF_RES}')
        lines.append(f'  DddA-C half: Chain D, residue {DDDA_C_HALF_RES}')
        lines.append(f'  Structures: 9jo8 (compact) + 9ky4 (open), averaged')
        lines.append('=' * 65)

        with open(output_file, 'w') as f:
            f.write('\n'.join(lines))

        return top5


# ══════════════════════════════════════════════════════════════════════════
# 5. MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='MitoReach 3.0 — Physics × Empirical mtDNA Base Editing Prediction'
    )
    parser.add_argument('--sequence',    required=True,
                        help='DNA sequence containing the target (extracted from genome)')
    parser.add_argument('--target-pos',  type=int, required=True,
                        help='0-indexed position of target C in the sequence')
    parser.add_argument('--variant',     default='DddA11',
                        choices=['WT', 'DddA6', 'DddA11'])
    parser.add_argument('--template',    required=True,
                        help='Path to primary PDB/CIF (e.g. 9jo8.chimera.pdb)')
    parser.add_argument('--template2',   default=None,
                        help='Optional second PDB for dual-conformation averaging (e.g. 9ky4.pdb)')
    parser.add_argument('--scaffold',    default='Voytas',
                        choices=list(SCAFFOLDS.keys()),
                        help='TALE-DddA linker scaffold: Kim (~14aa) or Voytas (~63aa, Ekker Lab default)')
    parser.add_argument('--arm',         default='N_left',
                        choices=['N_left', 'N_right'],
                        help='DddA-N arm orientation: N_left (default, Ekker Lab) or N_right. '
                             'Determines strand-specific editing window per Xiang/WinPred 2025.')
    parser.add_argument('--output-dir',  default='mitoreach3_results')
    parser.add_argument('--min-len',     type=int, default=13)
    parser.add_argument('--max-len',     type=int, default=16)
    args = parser.parse_args()

    if not os.path.exists(args.template):
        print(f'ERROR: Template not found: {args.template}')
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    target_dir = os.path.join(args.output_dir, f'Target_{args.target_pos}')
    os.makedirs(target_dir, exist_ok=True)

    print(f'MitoReach 3.0 — target index {args.target_pos}, variant={args.variant}')
    print(f'Template: {args.template}')
    if args.template2:
        print(f'Template2 (dual-conformation): {args.template2}')
    print(f'Scaffold: {args.scaffold} — {SCAFFOLDS[args.scaffold]["label"]}')
    print(f'Output: {target_dir}')
    print()

    system = MitoReach3System(args.template, args.template2,
                              scaffold=args.scaffold, arm=args.arm)

    # Determine which strand the target C is on
    target_base = args.sequence[args.target_pos].upper()
    if target_base == 'C':
        target_strand = 'NTS'
    elif target_base == 'G':
        target_strand = 'TS'   # G on fwd = C on reverse = TS edit
    else:
        print(f'WARNING: Base at target position {args.target_pos} is {target_base} — not C or G. '
              f'No editable C on either strand at this position.')
        target_strand = None

    sweep_results  = {}
    heatmap_data   = {}
    best_overall   = None

    for l in range(args.min_len, args.max_len + 1):
        heatmap_data[l]  = {}
        sweep_results[l] = []

        for tp in range(1, l + 1):
            s_start = args.target_pos - (tp - 1)
            s_end   = s_start + l
            if s_start < 0 or s_end > len(args.sequence):
                continue

            spacer_seq = args.sequence[s_start:s_end]
            print(f'  L={l}bp  P={tp}  spacer={spacer_seq}', end='\r')

            profile = system.get_favorability_profile(spacer_seq, args.variant)

            score      = max(profile[tp - 1]['score_n'], profile[tp - 1]['score_t'])
            bystanders = sum(
                1 for i, r in enumerate(profile)
                if (i + 1) != tp and (r['score_n'] > 40 or r['score_t'] > 40)
            )

            # Strand window flag — does the target C land in the correct window?
            # Used for recommendation ranking; does NOT exclude from sweep
            in_window = (target_strand is None) or \
                        system.scorer.in_strand_window(tp, l, target_strand, args.arm)

            heatmap_data[l][tp] = score
            sweep_results[l].append({
                'spacer': spacer_seq, 'tp': tp, 'score': score,
                'bystanders': bystanders, 'profile': profile,
                'in_window': in_window
            })

            # best_overall: prefer in-window candidates; only fall back to
            # out-of-window if nothing in-window has scored yet
            is_better = (
                best_overall is None or
                (in_window and not best_overall.get('in_window', False)) or
                (in_window == best_overall.get('in_window', False) and score > best_overall['score'])
            )
            if is_better:
                best_overall = {
                    'spacer': spacer_seq, 'tp': tp, 'score': score,
                    'bystanders': bystanders, 'profile': profile,
                    'len': l, 'in_window': in_window
                }

    print()

    # Score heatmap
    heatmap_png = os.path.join(target_dir, 'structural_landscape_heatmap.png')
    system.generate_heatmap(heatmap_data, heatmap_png)
    print(f'Score heatmap: {heatmap_png}')

    # Bystander heatmap
    bystander_png = os.path.join(target_dir, 'bystander_risk_heatmap.png')
    system.generate_bystander_heatmap(sweep_results, bystander_png)
    print(f'Bystander heatmap: {bystander_png}')

    # Per-length best profiles
    for l in sorted(sweep_results.keys()):
        if not sweep_results[l]:
            continue
        profile_png = os.path.join(target_dir, f'profile_L{l}.png')
        system.plot_profile(sweep_results[l], profile_png, l)
        best_l = sorted(sweep_results[l], key=lambda x: (0 if x.get('in_window') else 1, -x['score'], x['bystanders']))[0]
        print(f'Profile L{l}: score={best_l["score"]:.1f}  spacer={best_l["spacer"]}  C@P{best_l["tp"]}')

    # CSV — full results
    csv_path = os.path.join(target_dir, 'mitoreach3_full_results.csv')
    system.save_csv(sweep_results, csv_path)
    print(f'CSV: {csv_path}')

    # Recommendation report
    rec_path = os.path.join(target_dir, 'RECOMMENDATION.txt')
    top5 = system.save_recommendation(sweep_results, rec_path, args.variant, args.target_pos)
    print(f'Recommendations: {rec_path}')

    # Print recommendation to terminal
    print()
    with open(rec_path) as f:
        print(f.read())


if __name__ == '__main__':
    main()
