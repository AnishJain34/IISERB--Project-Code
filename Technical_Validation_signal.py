"""
Phase-wise summary of the raw Shimmer GSR (EDA) and PPG recordings -> ONE combined LaTeX table.

Combined Table Columns:
  Phase | Duration | SC (uS) | SkR (kOhm) | PPG (mV) | HR (bpm)

Phases included (7 rows):
  1. Baseline
  2. 2-Back Part 1
  3. 2-Back Part 2
  4. 2-Back (Whole)   [Part 1 + Part 2 combined]
  5. Speech           [Stressed group only]
  6. Rest             [Control group only]
  7. Speech/Rest      [Stressed + Control combined]

Outputs (OUTPUT_DIR):
  - table_EDA_PPG_combined.tex
  - table_combined_summary.csv
  - table_per_participant.csv
  - table_missing_files.csv
"""
import os
import glob
import gc
import numpy as np
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================
ROOT = os.environ.get("RAW_ROOT", r"D:\automate\EDA_Phase")
FILE_TAG = "EDA"
OUTPUT_DIR = os.environ.get("RAW_OUT", r"D:\automate\Table4_Combined_EDA_PPG")
CHUNK_SIZE = 100_000
SHOW_N = False            # Set True to include a column with participant count (n) per phase
VALUE_DECIMALS = 3        # e.g., 2.002 +/- 2.238
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. SELECTED PARTICIPANTS (N = 145)
# ============================================================
PARTICIPANTS = [
    "P6", "P7", "P9", "P10", "P11", "P12", "P16", "P20", "P23", "P25",
    "P26", "P29", "P30", "P31", "P34", "P38", "P39", "P41", "P43", "P46",
    "P47", "P48", "P50", "P51", "P52", "P53", "P55", "P57", "P58", "P59",
    "P61", "P63", "P65", "P67", "P68", "P70", "P71", "P73", "P76", "P77",
    "P79", "P81", "P82", "P83", "P84", "P85", "P87", "P88", "P89", "P90",
    "P91", "P92", "P93", "P95", "P96", "P98", "P99", "P100", "P101", "P102",
    "P104", "P105", "P106", "P108", "P109", "P110", "P111", "P112", "P114", "P115",
    "P116", "P117", "P118", "P119", "P121", "P122", "P123", "P125", "P130", "P132",
    "P133", "P134", "P135", "P136", "P137", "P138", "P139", "P140", "P144", "P146",
    "P150", "P151", "P152", "P153", "P158", "P160", "P161", "P164", "P165", "P166",
    "P167", "P206", "P207", "P209", "P211", "P213", "P214", "P226", "P229", "P231",
    "P233", "P236", "P237", "P238", "P239", "P240", "P242", "P243", "P244", "P245",
    "P247", "P248", "P250", "P251", "P254", "P255", "P258", "P259", "P261", "P263",
    "P264", "P266", "P267", "P268", "P269", "P270", "P271", "P272", "P273", "P277",
    "P281", "P283", "P285", "P287", "P288"
]
if os.environ.get("RAW_PARTICIPANTS"):
    PARTICIPANTS = [p.strip() for p in os.environ["RAW_PARTICIPANTS"].split(",") if p.strip()]

# ============================================================
# 3. EXPERIMENTAL PHASES (7 ROWS)
# ============================================================
PHASES = {
    "Baseline":   {"suffixes": ["Baseline"],                              "label": "Baseline"},
    "2BackPart1": {"suffixes": ["2BackPart1"],                            "label": "2-Back Part 1"},
    "2BackPart2": {"suffixes": ["2BackPart2"],                            "label": "2-Back Part 2"},
    "2BackWhole": {"suffixes": ["2BackPart1", "2BackPart2"],              "label": "2-Back (Whole)"},
    "Speech":     {"suffixes": ["SpeechRest_Stressed"],                   "label": "Speech"},
    "Rest":       {"suffixes": ["SpeechRest_Control"],                    "label": "Rest"},
    "SpeechRest": {"suffixes": ["SpeechRest_Stressed", "SpeechRest_Control"], "label": "Speech/Rest"},
}
PHASE_ORDER = list(PHASES.keys())

# ============================================================
# 4. RAW SIGNAL DEFINITIONS (EDA + PPG IN ONE TABLE)
# ============================================================
EDA_SIGNALS = {
    "GSR_Skin_Conductance_CAL": {"label": "SC",  "unit": r"$\mu$S"},
    "GSR_Skin_Resistance_CAL":  {"label": "SkR", "unit": r"k$\Omega$"},
}
PPG_SIGNALS = {
    "PPG_A13_CAL": {"label": "PPG", "unit": "mV"},
    "PPGtoHR_CAL": {"label": "HR",  "unit": "bpm"},
}

ALL_SIGNALS = {**EDA_SIGNALS, **PPG_SIGNALS}
ALL_SIGNAL_COLUMNS = list(ALL_SIGNALS.keys())

TABLE_CAPTION = (
    "Summary of raw EDA (GSR) and PPG recordings across all experimental phases. "
    "Values are reported as mean $\\pm$ standard deviation (SD) across participants. "
    "SC: skin conductance; SkR: skin resistance; PPG: raw optical pulse; HR: heart rate."
)
TABLE_LABEL = "tab:raw_eda_ppg_summary"


# ============================================================
# 5. FIND & READ RECORDING FILES (WITH PER-FILE CACHE)
# ============================================================
def find_phase_file(folder, pid, suffix):
    files = glob.glob(os.path.join(folder, f"{pid}_{suffix}_{FILE_TAG}.csv"))
    files = [
        f for f in files
        if "_COMPLETE" not in os.path.basename(f)
        and "_Phase_Summary" not in os.path.basename(f)
    ]
    return files[0] if files else None


def read_single_csv_stats(filepath):
    """Read one raw CSV in chunks and return raw sums, counts, samples, and duration."""
    print("   Reading:", os.path.basename(filepath))
    header = pd.read_csv(filepath, nrows=0, encoding="utf-8-sig")
    timestamp_col = next((c for c in header.columns if c.endswith("Timestamp_FormattedUnix_CAL")), None)
    if timestamp_col is None:
        raise ValueError(f"Timestamp column missing: {filepath}")

    actual = {s: next((c for c in header.columns if c.endswith(s)), None) for s in ALL_SIGNAL_COLUMNS}
    usecols = [timestamp_col] + [c for c in actual.values() if c is not None]

    sig_sum = {s: 0.0 for s in ALL_SIGNAL_COLUMNS}
    sig_count = {s: 0 for s in ALL_SIGNAL_COLUMNS}
    samples = 0
    file_min = file_max = None

    for chunk in pd.read_csv(filepath, usecols=usecols, chunksize=CHUNK_SIZE, encoding="utf-8-sig"):
        samples += len(chunk)
        ts = pd.to_datetime(chunk[timestamp_col], format="%d-%m-%Y %H:%M:%S.%f", errors="coerce").dropna()
        if not ts.empty:
            file_min = ts.min() if file_min is None else min(file_min, ts.min())
            file_max = ts.max() if file_max is None else max(file_max, ts.max())

        for signal, column in actual.items():
            if column is None:
                continue
            values = pd.to_numeric(chunk[column], errors="coerce")
            sig_sum[signal] += float(values.sum())
            sig_count[signal] += int(values.count())
        del chunk

    duration = 0.0
    if file_min is not None and file_max is not None:
        d = (file_max - file_min).total_seconds()
        if d > 0:
            duration = d

    gc.collect()
    return {
        "Duration_s": duration,
        "Samples": samples,
        "sum": sig_sum,
        "count": sig_count,
    }


def combine_file_stats(stats_list):
    """Combine cached file statistics (e.g. 2BackPart1 + 2BackPart2 -> 2BackWhole)."""
    total_dur = sum(st["Duration_s"] for st in stats_list)
    total_samples = sum(st["Samples"] for st in stats_list)
    result = {"Duration_s": total_dur, "Samples": total_samples}
    for s in ALL_SIGNAL_COLUMNS:
        tot_sum = sum(st["sum"][s] for st in stats_list)
        tot_cnt = sum(st["count"][s] for st in stats_list)
        result[s] = tot_sum / tot_cnt if tot_cnt > 0 else np.nan
    return result


# ============================================================
# 6. FORMATTING HELPERS
# ============================================================
def fmt_dur(seconds):
    total = int(round(seconds))
    return f"{total // 60}m {total % 60}s"


def fmt_sd_dur(seconds):
    total = int(round(seconds))
    return f"{total}s" if total < 60 else f"{total // 60}m {total % 60}s"


def fmt_duration(mean, sd):
    if pd.isna(mean):
        return "--"
    if pd.isna(sd):
        return f"{fmt_dur(mean)} (NA)"
    return f"{fmt_dur(mean)} $\\pm$ {fmt_sd_dur(sd)}"


def fmt_value(mean, sd, decimals=VALUE_DECIMALS):
    if pd.isna(mean):
        return "--"
    if pd.isna(sd):
        return f"{mean:.{decimals}f} (NA)"
    return f"{mean:.{decimals}f} $\\pm$ {sd:.{decimals}f}"


# ============================================================
# 7. PROCESS ALL PARTICIPANTS
# ============================================================
rows, missing = [], []
print("\n========== STARTING COMBINED RAW SENSOR SUMMARY (EDA + PPG) ==========")
print("Selected participants:", len(PARTICIPANTS))

for i, pid in enumerate(PARTICIPANTS, start=1):
    folder = os.path.join(ROOT, pid)
    print(f"\n[{i}/{len(PARTICIPANTS)}] Participant: {pid}")
    if not os.path.isdir(folder):
        print("   Participant folder missing")
        missing += [[pid, ph, "Participant folder missing"] for ph in PHASES]
        continue

    # Cache individual physical files so Part 1, Part 2, Stressed, Control are read ONCE
    file_cache = {}
    for suffix in ["Baseline", "2BackPart1", "2BackPart2", "SpeechRest_Stressed", "SpeechRest_Control"]:
        fp = find_phase_file(folder, pid, suffix)
        if fp is not None:
            try:
                file_cache[suffix] = read_single_csv_stats(fp)
            except Exception as error:
                missing.append([pid, suffix, f"Processing error: {error}"])
                print(f"   ERROR reading {suffix}: {error}")

    for phase_key, info in PHASES.items():
        matched_stats = [file_cache[s] for s in info["suffixes"] if s in file_cache]

        # Record true missing files (ignoring expected Stressed/Control exclusivity)
        if phase_key in ("Baseline", "2BackPart1", "2BackPart2"):
            for s in info["suffixes"]:
                if s not in file_cache:
                    missing.append([pid, phase_key, f"Missing file: {s}"])
        elif phase_key == "2BackWhole" and len(matched_stats) < 2:
            missing.append([pid, phase_key, "Incomplete 2-Back parts for Whole summary"])
            continue
        elif phase_key == "SpeechRest" and not matched_stats:
            missing.append([pid, phase_key, "Missing file: SpeechRest_Stressed / SpeechRest_Control"])

        if not matched_stats:
            continue

        combined = combine_file_stats(matched_stats)
        row = {
            "Participant": pid,
            "Phase": phase_key,
            "Duration_s": combined["Duration_s"],
            "Samples": combined["Samples"],
        }
        row.update({s: combined[s] for s in ALL_SIGNAL_COLUMNS})
        rows.append(row)
        print(f"   {info['label']:<15} | Duration: {combined['Duration_s']:.1f} s ({fmt_dur(combined['Duration_s'])})")


# ============================================================
# 8. SAVE PARTICIPANT-LEVEL DATA & COMBINED SUMMARY
# ============================================================
P = pd.DataFrame(rows)
if P.empty:
    raise SystemExit("No recordings were processed - check ROOT, participant list, and file names.")

P.to_csv(os.path.join(OUTPUT_DIR, "table_per_participant.csv"), index=False)
pd.DataFrame(missing, columns=["Participant", "Phase", "Reason"]).to_csv(
    os.path.join(OUTPUT_DIR, "table_missing_files.csv"), index=False
)

cols = ["Duration_s"] + ALL_SIGNAL_COLUMNS
summary = P.groupby("Phase")[cols].agg(["mean", "std"]).reindex(PHASE_ORDER)
counts = P.groupby("Phase")["Participant"].nunique().reindex(PHASE_ORDER)
summary.to_csv(os.path.join(OUTPUT_DIR, "table_combined_summary.csv"))


# ============================================================
# 9. BUILD SINGLE COMBINED EDA + PPG LATEX TABLE
# ============================================================
def build_combined_table():
    eda_cols = list(EDA_SIGNALS.keys())
    ppg_cols = list(PPG_SIGNALS.keys())
    n_eda = len(eda_cols)
    n_ppg = len(ppg_cols)

    lead_cols = 2 + (1 if SHOW_N else 0)  # Phase (+ n) + Duration
    eda_start = lead_cols + 1
    eda_end = lead_cols + n_eda
    ppg_start = eda_end + 1
    ppg_end = eda_end + n_ppg

    group_header = (
        ("" if not SHOW_N else "& ")
        + "& "
        + rf"& \multicolumn{{{n_eda}}}{{c}}{{\textbf{{EDA (GSR)}}}} "
        + rf"& \multicolumn{{{n_ppg}}}{{c}}{{\textbf{{PPG}}}} \\"
    )
    cmid = rf"\cmidrule(lr){{{eda_start}-{eda_end}}} \cmidrule(lr){{{ppg_start}-{ppg_end}}}"

    sub_header = (
        r"\textbf{Phase}"
        + (r" & \textbf{$n$}" if SHOW_N else "")
        + r" & \textbf{Duration}"
        + "".join(f" & \\textbf{{{ALL_SIGNALS[s]['label']} ({ALL_SIGNALS[s]['unit']})}}" for s in ALL_SIGNAL_COLUMNS)
        + r" \\"
    )

    body = []
    for phase_key, info in PHASES.items():
        cells = [info["label"]]
        if SHOW_N:
            cells.append(str(int(counts[phase_key])) if pd.notna(counts[phase_key]) else "0")
        cells.append(
            fmt_duration(
                summary.loc[phase_key, ("Duration_s", "mean")],
                summary.loc[phase_key, ("Duration_s", "std")],
            )
        )
        cells += [
            fmt_value(summary.loc[phase_key, (s, "mean")], summary.loc[phase_key, (s, "std")])
            for s in ALL_SIGNAL_COLUMNS
        ]
        body.append(" & ".join(cells) + r" \\")

        # Visual divider after Baseline and after 2-Back (Whole)
        if phase_key in ("Baseline", "2BackWhole"):
            body.append(r"\midrule")

    align = "l" + "c" * (1 + len(ALL_SIGNAL_COLUMNS) + (1 if SHOW_N else 0))

    return "\n".join([
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\small",
        rf"\caption{{{TABLE_CAPTION}}}",
        rf"\label{{{TABLE_LABEL}}}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{align}}}",
        r"\toprule",
        group_header,
        cmid,
        sub_header,
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
    ])


combined_tex = build_combined_table()
tex_path = os.path.join(OUTPUT_DIR, "table_EDA_PPG_combined.tex")
with open(tex_path, "w", encoding="utf-8") as f:
    f.write(combined_tex)

print("\n========== COMBINED TABLE GENERATED ==========")
print("Participants per phase:")
print(counts)
print("\n" + combined_tex)
print("Saved LaTeX table to:", tex_path)
