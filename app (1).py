"""
MitoReach 3.0 Web Interface — Ekker Lab, UT Austin
Input: species + genomic coordinates only. No manual sequence entry needed.
Engine: MitoReach3_Standalone.py (physics × empirical hybrid scoring)

Key improvements over 2.0:
  • Corrected SASD anchor (A:626 last RVD, not A:641)
  • Dual l_optimal: N-half 40Å, C-half 20Å
  • Empirical window layer (G1397, spacer-corrected)
  • DddA6 variant support
  • Dual-conformation averaging (9jo8 + 9ky4)
  • No flanking sequence input needed
"""

import streamlit as st
import subprocess
import sys
import os
import glob
import json
from pathlib import Path
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__))
SRC_DIR  = os.path.join(APP_DIR, 'mitoreach_source')
DATA_DIR = os.path.join(APP_DIR, 'data')
RESULTS  = os.path.join(APP_DIR, 'results')
VENV_PY  = sys.executable
ENGINE   = os.path.join(SRC_DIR, 'MitoReach3_Standalone.py')

PDB_9JO8    = os.path.join(DATA_DIR, '9jo8.chimera.pdb')   # compact state
PDB_9KY4    = os.path.join(DATA_DIR, '9ky4.pdb')           # open/variant state
os.makedirs(RESULTS, exist_ok=True)

sys.path.insert(0, SRC_DIR)

GENOMES = {
    "🐟 Zebrafish (D. rerio)":  os.path.join(DATA_DIR, 'zebrafish_mtDNA.gb'),
    "🧑 Human (H. sapiens)":    os.path.join(DATA_DIR, 'human_mtDNA.gb'),
    "🐭 Mouse (M. musculus)":   os.path.join(DATA_DIR, 'mouse_mtDNA.gb'),
}

COMP = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G', 'N': 'N'}

# ── Helpers ────────────────────────────────────────────────────────────────

def find_tc_cytosines(seq: str, genome_start: int):
    """
    Find all editable cytosines in seq on both strands.
    Returns list of dicts with genomic_pos, strand, seq_idx.
    """
    hits = []
    seq_up = seq.upper()
    for i, base in enumerate(seq_up):
        # NTS (top strand): C with T immediately 5' (TC context)
        if base == 'C':
            hits.append({
                'genomic_pos': genome_start + i,
                'strand': 'NTS',
                'seq_idx': i,
                'context': f"{seq_up[i-1]}C" if i > 0 else "?C",
            })
        # TS (bottom strand): GA on top = TC on bottom
        elif base == 'G' and i + 1 < len(seq_up) and seq_up[i + 1] == 'A':
            hits.append({
                'genomic_pos': genome_start + i,
                'strand': 'TS',
                'seq_idx': i,
                'context': 'TC',   # always TC on the bottom strand for GA top
            })
    return hits


def quick_score(seq: str, target_idx: int, spacer_len: int, tp: int) -> float:
    """
    Fast analytical score (no SASD) — same formula as 2.0 HEATMAP table
    but computed on the fly with the MitoReach 3.0 empirical window.
    Used for ranking candidates before running the full engine.
    """
    from mitoreach_source.MitoReach3_Standalone import ScoringEngine, COMP
    scorer = ScoringEngine()
    s_start = target_idx - (tp - 1)
    s_end   = s_start + spacer_len
    if s_start < 0 or s_end > len(seq):
        return 0.0
    spacer = seq[s_start:s_end]
    ctx = scorer.get_context(spacer, tp - 1)
    # analytical angle + scaffold-specific l_opt
    angle = max(20.0, 90.0 - abs(tp - (spacer_len + 1) / 2.0) * 10.0)
    from MitoReach3_Standalone import SCAFFOLDS
    sc = SCAFFOLDS.get(scaffold_flag, SCAFFOLDS['Voytas'])
    return scorer.compute_position_score(
        sc['l_opt_N'], sc['l_opt_C'], angle, tp, spacer_len, ctx, 'DddA11',
        l_opt_N=sc['l_opt_N'], l_opt_C=sc['l_opt_C'],
        sigma_sq=sc['sigma_sq'], sasd_cut=sc['sasd_cutoff']
    )


def best_quick_score(seq: str, target_idx: int) -> dict:
    best = {'score': 0, 'spacer': '', 'spacer_len': 0, 'tp': 0}
    for l in range(13, 18):
        for tp in range(1, l + 1):
            s = quick_score(seq, target_idx, l, tp)
            if s > best['score']:
                s_start = target_idx - (tp - 1)
                best = {
                    'score': s, 'spacer': seq[s_start:s_start + l],
                    'spacer_len': l, 'tp': tp
                }
    return best


def score_label(s: float) -> str:
    if s >= 60:  return "🟢 Permissive"
    if s >= 40:  return "🟡 Moderate"
    if s >= 25:  return "🟠 Low"
    return "🔴 Non-permissive"


# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MitoReach 3.0 — Ekker Lab",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 MitoReach 3.0")
st.caption("Ekker Lab · UT Austin · Physics × Empirical hybrid scoring · "
           "SASD anchored to last RVD (A:626) · 9jo8 + 9ky4 dual-conformation")

# ── Genome loader (cached) ─────────────────────────────────────────────────
@st.cache_resource
def load_genome(path: str):
    from mitoreach_source.genome_parser import GenomeParser
    return GenomeParser(path)


# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Settings")

    species      = st.selectbox("Species:", list(GENOMES.keys()))
    genome_path  = GENOMES[species]

    variant      = st.radio(
        "DddA variant:",
        ["DddA11 (any C)", "WT (TC only)"],
        index=0
    )
    variant_flag = "WT" if variant.startswith("WT") else "DddA11"

    scaffold = st.radio(
        "TALE scaffold / linker:",
        ["Voytas (long, ~63aa)", "Kim (short, ~14aa)"],
        index=0,
        help="Voytas linker (~63aa) gives broader reach and wider window. "
             "Kim scaffold (~14aa) matches 9jo8/9ky4 cryo-EM geometry."
    )
    scaffold_flag = "Kim" if "Kim" in scaffold else "Voytas"

    arm = st.radio(
        "DddA-N arm orientation:",
        ["N_left (default — Ekker Lab)", "N_right"],
        index=0,
        help="DddA-N on left TALE arm (standard Ekker Lab design) edits TS Cs at positions C8–C(8+L-10) "
             "and NTS Cs at C3'–C8'. Swap to N_right if your construct has DddA-N on the right arm. "
             "Per Xiang/WinPred 2025 (PMID 40934924)."
    )
    arm_flag = "N_right" if "N_right" in arm else "N_left"

    dual_conformation = st.checkbox(
        "Dual-conformation averaging (9jo8 + 9ky4) — doubles runtime on free CPU",
        value=False,
        help="Averages scores from compact (9jo8) and open (9ky4) cryo-EM states. More accurate but 2× slower. Disable on free CPU tier."
    )

    st.markdown("---")
    st.markdown("**Score guide:**")
    st.markdown("🟢 Permissive ≥ 60")
    st.markdown("🟡 Moderate 40–59")
    st.markdown("🟠 Low 25–39")
    st.markdown("🔴 Non-permissive < 25")
    st.markdown("---")
    st.markdown("**Physics anchors (v3.0):**")
    st.caption("TALE C-term: A:626 (last RVD)\nDddA-N: D:1290 | DddA-C: D:1398\n"
               "Voytas: l_opt_N=79.8Å, l_opt_C=41.2Å, cutoff=150Å\n"
               "Kim:    l_opt_N=37.6Å, l_opt_C=19.4Å, cutoff=75Å")
    st.markdown("---")
    st.caption("Engine: MitoReach3_Standalone.py\nTemplates: 9jo8.chimera.pdb + 9ky4.pdb")


# ══════════════════════════════════════════════════════════════════════════
# LOAD GENOME
# ══════════════════════════════════════════════════════════════════════════
try:
    genome    = load_genome(genome_path)
    gene_list = sorted([g['name'] for g in genome.list_genes()])
except Exception as e:
    st.error(f"Could not load genome: {e}")
    st.stop()


# ══════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════
tab_run, tab_genes, tab_results = st.tabs([
    "▶ Run Analysis", "📋 Gene List", "📁 Past Results"
])

# ────────────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────────────
# TAB 1 — RUN ANALYSIS
# ──────────────────────────────────────────────────────────────────────────
with tab_run:
    st.subheader("Target Selection")

    input_mode = st.radio(
        "Input by:", ["Genomic coordinate", "Custom sequence"], horizontal=True
    )

    # Shared state
    region_seq        = None
    seq_idx_0         = None
    gpos              = None

    # ── Genomic coordinate mode ───────────────────────────────────────────
    if input_mode == "Genomic coordinate":
        target_genomic_pos = st.number_input(
            "Target position (1-indexed, mtDNA coordinate):",
            min_value=1, max_value=genome.genome_length, value=3995,
        )

        window_bp   = 50  # fixed buffer — no UI input needed
        coord_start = max(1, int(target_genomic_pos) - window_bp)
        coord_end   = min(genome.genome_length, int(target_genomic_pos) + window_bp)

        gene_at_pos = None
        for g in genome.list_genes():
            if g["start"] <= target_genomic_pos <= g["end"]:
                gene_at_pos = g; break
        if gene_at_pos:
            st.info(f"Position **{target_genomic_pos}** is in **{gene_at_pos['name']}** "
                    f"({gene_at_pos['start']}\u2013{gene_at_pos['end']}, "
                    f"{gene_at_pos['end']-gene_at_pos['start']+1} bp)")
        else:
            st.info(f"Position **{target_genomic_pos}** \u2014 intergenic region")

        region_seq = genome.extract_sequence(coord_start, coord_end)
        st.markdown(f"**Region:** `{coord_start}\u2013{coord_end}` ({len(region_seq)} bp)")

        all_hits   = find_tc_cytosines(region_seq, coord_start)
        target_hit = next((h for h in all_hits if h["genomic_pos"] == target_genomic_pos), None)

        if target_hit is None:
            st.error(f"Position {target_genomic_pos} is not an editable cytosine. Try an adjacent position.")
            region_seq = None
        else:
            seq_idx_0 = target_hit["seq_idx"]
            gpos      = target_hit["genomic_pos"]
            st.success(
                f"\u2705 **Position {target_genomic_pos}** \u2014 "
                f"Strand: **{target_hit['strand']}** | "
                f"Context: **{target_hit['context']}** | Ready for physics analysis"
            )

    # ── Custom sequence mode (validation) ────────────────────────────────
    else:
        st.markdown(
            "**Validation mode** \u2014 paste your own sequence and specify the target C. "
            "Use this to validate a spacer design from another tool."
        )
        col_s1, col_s2 = st.columns([3, 1])
        with col_s1:
            raw_seq = st.text_area(
                "Paste sequence (20\u2013200 bp, DNA):",
                value="", height=80,
                placeholder="e.g. TATTAAAGAACCCATTCGACCATCTATGGCT"
            )
        with col_s2:
            custom_pos_input = st.number_input(
                "Target C position (1-indexed):", min_value=1, max_value=200, value=8
            )

        if raw_seq.strip():
            _seq = raw_seq.strip().upper().replace(" ", "").replace("\n", "")
            _len = len(_seq)
            if _len < 10:
                st.error("Sequence too short \u2014 need at least 10 bp.")
            elif _len > 200:
                st.error("Sequence too long \u2014 maximum 200 bp.")
            elif custom_pos_input < 1 or custom_pos_input > _len:
                st.error(f"Position {custom_pos_input} out of range (sequence is {_len} bp).")
            elif _seq[custom_pos_input - 1] != "C":
                # Check complementary strand — G on input = C on complement
                _complement = {"A": "T", "T": "A", "G": "C", "C": "G", "N": "N"}
                _rc = "".join(_complement.get(b, "N") for b in reversed(_seq))
                _rc_pos = _len - custom_pos_input  # 0-indexed position on rc strand
                if _rc[_rc_pos] == "C":
                    # Valid — target C is on the complementary strand
                    region_seq = _rc
                    seq_idx_0  = _rc_pos
                    gpos       = custom_pos_input
                    _ctx = (_rc[_rc_pos-1] + "C") if _rc_pos > 0 else "C"
                    st.info(
                        f"ℹ️ Position {custom_pos_input} is **G** on input strand — "
                        f"using **complementary strand** (C at equivalent position). "
                        f"Context: **{_ctx}** | Strand: TS"
                    )
                    st.success(
                        f"\u2705 Position {_len - _rc_pos} — Strand: TS | "
                        f"Context: {_ctx} | Ready for physics analysis"
                    )
                else:
                    st.error(f"Position {custom_pos_input} is **{_seq[custom_pos_input-1]}** on input strand "
                             f"and **{_rc[_rc_pos]}** on complementary strand — neither is C.")
            else:
                region_seq = _seq
                seq_idx_0  = custom_pos_input - 1
                gpos       = custom_pos_input
                _ctx = (_seq[seq_idx_0-1] + "C") if seq_idx_0 > 0 else "C"
                st.success(
                    f"\u2705 Position {custom_pos_input} is **C** \u2014 "
                    f"Context: **{_ctx}** | Sequence: {_len} bp | Ready for physics analysis"
                )

    # ── Spacer selector + Run ─────────────────────────────────────────────
    if region_seq and seq_idx_0 is not None:
        from MitoReach3_Standalone import ScoringEngine
        _scorer = ScoringEngine()

        _length_scores = {}
        for _l in range(13, 18):
            best_s = 0
            for _tp in range(1, _l + 1):
                _ss = seq_idx_0 - (_tp - 1)
                _se = _ss + _l
                if _ss < 0 or _se > len(region_seq): continue
                _win = _scorer.empirical_window_weight(_tp, _l, "HC", variant_flag)
                if _win > best_s: best_s = _win
            _length_scores[_l] = best_s
        top2 = set(sorted(_length_scores, key=_length_scores.get, reverse=True)[:2])

        st.markdown("---")
        st.subheader("\u25b6 Run Full Physics Engine")
        st.markdown(
            "Select spacer lengths \u2014 full primary SASD bottleneck scoring runs for each. "
            "**~8 min per length on free CPU.**"
        )

        col_cb = st.columns(5)
        selected_lengths = []
        for i, _l in enumerate(range(13, 18)):
            if col_cb[i].checkbox(f"L={_l}", value=(_l in top2), key=f"len_{_l}"):
                selected_lengths.append(_l)

        if not selected_lengths:
            st.warning("Select at least one spacer length.")

        n_sel   = len(selected_lengths)
        est_min = n_sel * 8

        col_r1, col_r2 = st.columns([1, 3])
        with col_r1:
            run_btn = st.button("\u25b6 Run Physics Engine", type="primary",
                                disabled=not selected_lengths)
        with col_r2:
            st.caption(f"{n_sel} length(s) | Est. ~{est_min} min | {variant_flag} | {scaffold_flag} | {arm_flag}")

        if run_btn and selected_lengths:
            from datetime import datetime as _dt
            run_ts    = _dt.now().strftime("%H%M%S")
            out_label = f"pos{gpos}_{variant_flag}_v3_{run_ts}"
            out_dir   = os.path.join(RESULTS, out_label)
            os.makedirs(out_dir, exist_ok=True)

            # Trim sequence to ±20bp around target for SASD performance
            # Full 100bp window is needed for TC scanning, but SASD only needs
            # enough sequence for the spacer lengths being run (max 17bp + 3bp buffer each side)
            SASD_BUFFER = 20
            trim_start  = max(0, seq_idx_0 - SASD_BUFFER)
            trim_end    = min(len(region_seq), seq_idx_0 + SASD_BUFFER + 1)
            trimmed_seq = region_seq[trim_start:trim_end]
            trimmed_idx = seq_idx_0 - trim_start  # recalculate target index in trimmed seq

            # Build lengths display string showing exact selections (not a range)
            lengths_str = ", ".join(f"L={l}" for l in sorted(selected_lengths))

            # Run each selected length individually to avoid running unselected lengths
            # (min/max range would incorrectly include lengths between non-consecutive selections)
            all_stdout = []
            last_returncode = 0
            last_stderr = ""

            with st.spinner(f"Running full SASD physics \u2014 pos {gpos}, "
                            f"{lengths_str} (~{est_min} min)"):
                len_outdirs = {}   # _l -> per-length output dir
                for _l in sorted(selected_lengths):
                    len_out = os.path.join(out_dir, f"L{_l}")
                    os.makedirs(len_out, exist_ok=True)
                    len_outdirs[_l] = len_out
                    cmd = [
                        VENV_PY, ENGINE,
                        "--sequence",   trimmed_seq,
                        "--target-pos", str(trimmed_idx),
                        "--variant",    variant_flag,
                        "--scaffold",   scaffold_flag,
                        "--arm",        arm_flag,
                        "--template",   PDB_9JO8,
                        "--output-dir", len_out,
                        "--min-len",    str(_l),
                        "--max-len",    str(_l),
                    ]
                    if dual_conformation and os.path.exists(PDB_9KY4):
                        cmd += ["--template2", PDB_9KY4]

                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
                    all_stdout.append(result.stdout)
                    if result.returncode != 0:
                        last_returncode = result.returncode
                        last_stderr = result.stderr
                        break  # stop on first error

            if last_returncode != 0:
                st.error("Engine error:")
                st.code(last_stderr[-3000:] if last_stderr else "(no output)")
            else:
                st.success("\u2705 Complete!")
                st.code("\n".join(all_stdout))

                # Collect all per-length result subdirs
                all_target_subdirs = []
                for _l, len_out in len_outdirs.items():
                    ts = os.path.join(len_out, f"Target_{trimmed_idx}")
                    if not os.path.isdir(ts):
                        subdirs = sorted(glob.glob(os.path.join(len_out, "Target_*")))
                        ts = subdirs[-1] if subdirs else None
                    if ts and os.path.isdir(ts):
                        all_target_subdirs.append((_l, ts))

                if not all_target_subdirs:
                    st.warning("⚠️ No result directories found.")
                else:
                    # Collect all PNGs and CSVs across all lengths
                    all_pngs  = []
                    all_csvs  = []
                    all_recs  = []
                    for _l, ts in all_target_subdirs:
                        all_pngs  += sorted(glob.glob(os.path.join(ts, "*.png")))
                        all_csvs  += sorted(glob.glob(os.path.join(ts, "*.csv")))
                        rec = os.path.join(ts, "RECOMMENDATION.txt")
                        if os.path.exists(rec):
                            all_recs.append((_l, rec))

                    # Show recommendation for each length
                    # Show recommendations per length (once only, at top)
                    for _l, rec_path in all_recs:
                        with open(rec_path) as f:
                            rec_text = f.read()
                        st.markdown(f"### 🎯 Recommendations — L={_l}bp")
                        st.code(rec_text, language=None)

                    heatmaps     = [p for p in all_pngs if "structural_landscape" in p]
                    byst_heatmap = [p for p in all_pngs if "bystander" in p]
                    profiles     = [p for p in all_pngs if "profile" in p]

                    # Combined heatmap across all lengths from CSV data
                    if all_csvs:
                        import pandas as pd, matplotlib
                        matplotlib.use('Agg')
                        import matplotlib.pyplot as plt
                        import numpy as np, io as _io

                        dfs = []
                        for csv_f in all_csvs:
                            try:
                                dfs.append(pd.read_csv(csv_f))
                            except Exception:
                                pass
                        if dfs:
                            df_all = pd.concat(dfs, ignore_index=True)
                            lengths = sorted(df_all['spacer_len'].unique())
                            max_len = max(lengths)
                            score_grid = np.zeros((len(lengths), max_len))
                            byst_grid  = np.zeros((len(lengths), max_len))
                            for i, l in enumerate(lengths):
                                sub = df_all[df_all['spacer_len'] == l]
                                for _, row in sub.iterrows():
                                    tp = int(row['C_pos_in_spacer']) - 1
                                    if 0 <= tp < max_len:
                                        score_grid[i, tp] = row['max_score']
                                        byst_grid[i, tp]  = row['bystander_Cs']

                            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(12, max_len), 5),
                                                            gridspec_kw={'height_ratios': [1, 1]})
                            im1 = ax1.imshow(score_grid, aspect='auto', cmap='RdYlGn',
                                             origin='lower', vmin=0, vmax=100)
                            plt.colorbar(im1, ax=ax1, label='Score (0–100)')
                            ax1.set_yticks(range(len(lengths)))
                            ax1.set_yticklabels([f'{l}bp' for l in lengths])
                            ax1.set_xticks(range(max_len))
                            ax1.set_xticklabels(range(1, max_len + 1))
                            ax1.set_title('Target C Favorability (higher = better)', fontsize=11)
                            for i, l in enumerate(lengths):
                                sub = df_all[df_all['spacer_len'] == l]
                                for _, row in sub.iterrows():
                                    tp = int(row['C_pos_in_spacer']) - 1
                                    v = row['max_score']
                                    if v > 0:
                                        ax1.text(tp, i, f'{int(v)}', ha='center', va='center',
                                                 fontsize=7, color='white' if v > 70 or v < 25 else 'black')

                            im2 = ax2.imshow(byst_grid, aspect='auto', cmap='RdYlGn_r',
                                             origin='lower', vmin=0, vmax=max(4, byst_grid.max()))
                            plt.colorbar(im2, ax=ax2, label='Bystander Cs')
                            ax2.set_yticks(range(len(lengths)))
                            ax2.set_yticklabels([f'{l}bp' for l in lengths])
                            ax2.set_xticks(range(max_len))
                            ax2.set_xticklabels(range(1, max_len + 1))
                            ax2.set_title('Bystander Risk (green = 0 bystanders = clean edit)', fontsize=11)
                            ax1.set_ylabel('Spacer Length')
                            ax2.set_ylabel('Spacer Length')
                            ax2.set_xlabel('Target C Position in Spacer')
                            plt.tight_layout()

                            hm_buf = _io.BytesIO()
                            plt.savefig(hm_buf, dpi=200, bbox_inches='tight')
                            plt.close()
                            hm_buf.seek(0)

                            st.markdown("**Landscape heatmaps (all lengths combined):**")
                            hcol1, hcol2 = st.columns([2, 1])
                            with hcol1:
                                st.image(Image.open(hm_buf), use_container_width=True)
                            with hcol2:
                                hm_buf.seek(0)
                                st.download_button("⬇️ Combined heatmap (PNG)", hm_buf,
                                    file_name=f"mitoreach3_pos{gpos}_combined_heatmap.png",
                                    mime="image/png", key=f"dl_hm_combined_{gpos}")

                    if profiles:
                        st.markdown("**Favorability profiles by spacer length:**")
                        for i in range(0, len(profiles), 2):
                            c1, c2 = st.columns(2)
                            with c1:
                                lbl = os.path.basename(profiles[i])
                                st.image(Image.open(profiles[i]),
                                         caption=lbl, use_container_width=True)
                                with open(profiles[i], "rb") as f:
                                    st.download_button(f"⬇️ {lbl}", f,
                                        file_name=f"mitoreach3_pos{gpos}_{lbl}",
                                        mime="image/png", key=f"dl_prof_{gpos}_{i}")
                            if i + 1 < len(profiles):
                                with c2:
                                    lbl2 = os.path.basename(profiles[i+1])
                                    st.image(Image.open(profiles[i+1]),
                                             caption=lbl2, use_container_width=True)
                                    with open(profiles[i+1], "rb") as f:
                                        st.download_button(f"⬇️ {lbl2}", f,
                                            file_name=f"mitoreach3_pos{gpos}_{lbl2}",
                                            mime="image/png", key=f"dl_prof_{gpos}_{i+1}")

                    csv_path = all_csvs[0] if all_csvs else None
                    if csv_path and os.path.exists(csv_path):
                        import pandas as pd
                        results_df = pd.read_csv(csv_path)
                        top = results_df.nlargest(10, "max_score").reset_index(drop=True)
                        st.markdown("**Top 10 positions by score (first length):**")
                        st.dataframe(top, use_container_width=True)
                        with open(csv_path, "rb") as f:
                            st.download_button(
                                "⬇️ Download full results CSV", f,
                                file_name=f"mitoreach3_pos{gpos}_full_results.csv",
                                mime="text/csv", key=f"dl_csv_cur_{gpos}"
                            )

                    # Download rec TXT per length (no duplicate display — already shown above)
                    for li, (_l, rec_path) in enumerate(all_recs):
                        with open(rec_path, "rb") as f:
                            st.download_button(
                                f"⬇️ Download recommendations L={_l}bp (TXT)", f,
                                file_name=f"mitoreach3_pos{gpos}_L{_l}_recommendations.txt",
                                mime="text/plain", key=f"dl_rec_cur_{gpos}_{_l}_{li}"
                            )

                    # ── Download everything as ZIP ────────────────────────
                    st.markdown("---")
                    import zipfile, io
                    zip_buf = io.BytesIO()
                    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                        for _l, ts in all_target_subdirs:
                            for fp in sorted(glob.glob(os.path.join(ts, "*"))):
                                if os.path.isfile(fp):
                                    zf.write(fp, arcname=f"L{_l}/{os.path.basename(fp)}")
                    zip_buf.seek(0)
                    st.download_button(
                        "⬇️ Download all results (ZIP — all lengths, PNGs + CSV + report)",
                        zip_buf,
                        file_name=f"mitoreach3_pos{gpos}_{variant_flag}_{scaffold_flag}_results.zip",
                        mime="application/zip", key=f"dl_zip_{gpos}"
                    )
# ──────────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────────
# TAB 2 — GENE LIST
# ──────────────────────────────────────────────────────────────────────────
with tab_genes:
    st.subheader(f"Genes — {species} mtDNA ({genome.genome_length} bp)")
    import pandas as pd
    gene_rows = []
    for g in genome.list_genes():
        gene_rows.append({
            'Gene': g['name'],
            'Start': g['start'],
            'End': g['end'],
            'Length (bp)': g['end'] - g['start'] + 1,
            'Strand': '+' if g.get('strand', 1) == 1 else '-',
            'Product': g.get('product', ''),
        })
    st.dataframe(pd.DataFrame(gene_rows), use_container_width=True, height=500)


# ──────────────────────────────────────────────────────────────────────────
# TAB 3 — PAST RESULTS
# ──────────────────────────────────────────────────────────────────────────
with tab_results:
    st.subheader("Previously run analyses")
    result_dirs = sorted(glob.glob(os.path.join(RESULTS, "*")), reverse=True)

    if not result_dirs:
        st.info("No results yet. Run an analysis in the ▶ Run Analysis tab.")
    else:
        for rdir in result_dirs:
            label = os.path.basename(rdir)
            pngs  = sorted(glob.glob(os.path.join(rdir, '**', '*.png'), recursive=True))
            csvs  = sorted(glob.glob(os.path.join(rdir, '**', '*.csv'), recursive=True))

            with st.expander(f"📂 {label} ({len(pngs)} plot(s))"):
                heatmaps  = [p for p in pngs if 'structural_landscape' in p]
                byst_maps = [p for p in pngs if 'bystander' in p]
                profiles  = [p for p in pngs if 'profile' in p]

                if heatmaps or byst_maps:
                    hc1, hc2 = st.columns(2)
                    with hc1:
                        if heatmaps:
                            st.image(Image.open(heatmaps[0]),
                                     caption="Score heatmap", use_container_width=True)
                            with open(heatmaps[0], "rb") as f:
                                st.download_button("⬇️ Score heatmap (PNG)", f,
                                    file_name=f"{label}_score_heatmap.png",
                                    mime="image/png", key=f"prev_hm_{label}")
                    with hc2:
                        if byst_maps:
                            st.image(Image.open(byst_maps[0]),
                                     caption="Bystander risk", use_container_width=True)
                            with open(byst_maps[0], "rb") as f:
                                st.download_button("⬇️ Bystander heatmap (PNG)", f,
                                    file_name=f"{label}_bystander.png",
                                    mime="image/png", key=f"prev_byst_{label}")

                if profiles:
                    for i in range(0, len(profiles), 2):
                        c1, c2 = st.columns(2)
                        with c1:
                            lbl = os.path.basename(profiles[i])
                            st.image(Image.open(profiles[i]),
                                     caption=lbl, use_container_width=True)
                            with open(profiles[i], "rb") as f:
                                st.download_button(f"⬇️ {lbl}", f,
                                    file_name=f"{label}_{lbl}",
                                    mime="image/png", key=f"prev_prof_{label}_{i}")
                        if i + 1 < len(profiles):
                            with c2:
                                lbl2 = os.path.basename(profiles[i + 1])
                                st.image(Image.open(profiles[i + 1]),
                                         caption=lbl2, use_container_width=True)
                                with open(profiles[i + 1], "rb") as f:
                                    st.download_button(f"⬇️ {lbl2}", f,
                                        file_name=f"{label}_{lbl2}",
                                        mime="image/png", key=f"prev_prof_{label}_{i+1}")

                if csvs:
                    import pandas as pd
                    for ci, csv_f in enumerate(csvs):
                        df_c = pd.read_csv(csv_f)
                        top  = df_c.nlargest(5, 'max_score')
                        st.markdown(f"**Top 5 — {os.path.basename(csv_f)}:**")
                        st.dataframe(top, use_container_width=True)
                        with open(csv_f, "rb") as f:
                            st.download_button(f"⬇️ Download {os.path.basename(csv_f)}", f,
                                file_name=f"{label}_{os.path.basename(csv_f)}",
                                mime="text/csv", key=f"prev_csv_{label}_{ci}")

                # RECOMMENDATION.txt
                rec_files = sorted(glob.glob(os.path.join(rdir, '**', 'RECOMMENDATION.txt'), recursive=True))
                for ri, rec_f in enumerate(rec_files):
                    with open(rec_f, "rb") as f:
                        st.download_button("⬇️ Download recommendation report (TXT)", f,
                            file_name=f"{label}_recommendations_{ri}.txt",
                            mime="text/plain", key=f"prev_rec_{label}_{ri}")

                # Download all as ZIP
                st.markdown("---")
                import zipfile, io
                zip_buf = io.BytesIO()
                all_files = sorted(glob.glob(os.path.join(rdir, '**', '*'), recursive=True))
                with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    for fp in all_files:
                        if os.path.isfile(fp):
                            zf.write(fp, arcname=os.path.relpath(fp, rdir))
                zip_buf.seek(0)
                st.download_button(
                    "⬇️ Download all results (ZIP — PNGs + CSV + report)",
                    zip_buf,
                    file_name=f"{label}_all_results.zip",
                    mime="application/zip", key=f"prev_zip_{label}"
                )
