import os
import warnings
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore")

# ================================================================
# CONFIGURATION
# ================================================================

DATA_DIR = r"C:\Users\Admin\Downloads\Step1"

ROSTER_FILE = (
    r"C:\Users\Admin\Downloads"
    r"\Selected_Participants_Combined_Phase_Features"
    r"\participants_145_self_report.csv"
)

TOP20_EDA_FILE = os.path.join(
    DATA_DIR,
    "top20_EDA.csv",
)

TOP20_PPG_FILE = os.path.join(
    DATA_DIR,
    "top20_PPG.csv",
)

OUTPUT_DIR = os.path.join(
    DATA_DIR,
    "Activity_Phase_Recognition_Output",
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "Activity_Phase_Recognition_"
    "5Fold_StratifiedGroup_ParticipantMean.csv",
)

N_SPLITS = 5
SEED = 42


# ================================================================
# LOAD PARTICIPANTS
# ================================================================

roster = pd.read_csv(ROSTER_FILE)

participant_ids = set(
    roster["Participant"]
    .astype(str)
    .str.strip()
    .str.upper()
)


def load_phase(filename, phase_label):
    path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(path)

    df["Participant"] = (
        df["Participant"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df = df[
        df["Participant"].isin(participant_ids)
    ].copy()

    df["Phase_Label"] = phase_label

    return df


baseline = load_phase(
    "Baseline.csv",
    "Baseline",
)

two_back = load_phase(
    "2backPart12.csv",
    "2BackWhole",
)

speech_rest = load_phase(
    "SpeechRest.csv",
    "SpeechRest",
)

condition = (
    speech_rest["Condition"]
    .astype(str)
    .str.strip()
    .str.lower()
)

speech = speech_rest[
    condition == "stressed"
].copy()

speech["Phase_Label"] = "Speech"

rest = speech_rest[
    condition == "control"
].copy()

rest["Phase_Label"] = "Rest"

two_back_part1 = two_back[
    two_back["Phase"] == "2BackPart1"
].copy()

two_back_part1["Phase_Label"] = "2BackPart1"


two_back_part2 = two_back[
    two_back["Phase"] == "2BackPart2"
].copy()

two_back_part2["Phase_Label"] = "2BackPart2"


phase_data = {
    "Baseline": baseline,
    "2BackPart1": two_back_part1,
    "2BackPart2": two_back_part2,
    "2BackWhole": two_back,
    "Speech": speech,
    "Rest": rest,
}


# ================================================================
# IDENTIFY ALL FEATURES
# ================================================================

meta_columns = {
    "Participant",
    "Phase",
    "Phase_Label",
    "Condition",
    "EDA_Source_File",
    "Window_Index",
    "Window_Start_sec",
    "Window_End_sec",
    "Window_Start",
    "Window_End",
}

common_columns = set.intersection(
    *[
        set(frame.columns)
        for frame in phase_data.values()
    ]
)

common_columns = common_columns - meta_columns

all_eda_features = sorted(
    [
        col
        for col in common_columns
        if not (
            col.startswith("HRV_")
            or col.startswith("HR_")
            or col.startswith("PPI_")
        )
    ]
)

all_ppg_features = sorted(
    [
        col
        for col in common_columns
        if (
            col.startswith("HRV_")
            or col.startswith("HR_")
            or col.startswith("PPI_")
        )
    ]
)


# ================================================================
# LOAD EXISTING TOP-20% FEATURES
# ================================================================

top20_eda = pd.read_csv(
    TOP20_EDA_FILE
)["Feature"].dropna().astype(str).tolist()

top20_ppg = pd.read_csv(
    TOP20_PPG_FILE
)["Feature"].dropna().astype(str).tolist()


# Check that selected features exist in the phase files.
for feature in top20_eda + top20_ppg:
    for phase_name, phase_df in phase_data.items():
        if feature not in phase_df.columns:
            raise KeyError(
                f"{feature} is missing from {phase_name}.csv"
            )


# ================================================================
# FEATURE SETS FOR TABLE PANELS
# ================================================================

feature_sets = {
    "PPG/HRV": {
        "All Features": all_ppg_features,
        "Top 20%": top20_ppg,
    },
    "EDA": {
        "All Features": all_eda_features,
        "Top 20%": top20_eda,
    },
    "Fused": {
        "All Features": (
            all_ppg_features + all_eda_features
        ),
        "Top 20%": (
            top20_ppg + top20_eda
        ),
    },
}


# ================================================================
# MEAN OF ALL WINDOWS PER PARTICIPANT AND PHASE
# ================================================================

def participant_phase_mean(
    df,
    feature_columns,
):
    work = df.copy()

    for feature in feature_columns:
        work[feature] = pd.to_numeric(
            work[feature],
            errors="coerce",
        )

    work[feature_columns] = work[
        feature_columns
    ].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return (
        work.groupby(
            ["Participant", "Phase_Label"],
            as_index=False,
        )[feature_columns]
        .mean()
    )


# ================================================================
# CLASSIFICATION TASKS
# ================================================================

tasks = {
    "Baseline vs 2BackPart1": [
        "Baseline",
        "2BackPart1",
    ],
    "Baseline vs 2BackPart2": [
        "Baseline",
        "2BackPart2",
    ],
    "Baseline vs 2BackWhole": [
        "Baseline",
        "2BackWhole",
    ],
    "Baseline vs Speech": [
    "Baseline",
    "Speech",
],

"Baseline vs Rest": [
    "Baseline",
    "Rest",
],
}


# ================================================================
# RUN PIPELINE
# ================================================================

results = []

for task_name, phase_labels in tasks.items():

    print("\n" + "=" * 80)
    print(task_name)
    print("=" * 80)

    task_windows = pd.concat(
        [
            phase_data[phase]
            for phase in phase_labels
        ],
        ignore_index=True,
    )

    label_map = {
        phase_labels[0]: 0,
        phase_labels[1]: 1,
    }

    for modality, selections in feature_sets.items():

        for selection_name, features in selections.items():

            if not features:
                continue

            # Mean of all windows for each participant and phase.
            participant_data = participant_phase_mean(
                task_windows,
                features,
            )

            participant_data["Label"] = (
                participant_data["Phase_Label"]
                .map(label_map)
            )

            if participant_data["Label"].isna().any():
                raise ValueError(
                    f"Invalid phase label found in {task_name}"
                )

            X = participant_data[
                features
            ].to_numpy(dtype=float)

            y = participant_data[
                "Label"
            ].to_numpy(dtype=int)

            groups = participant_data[
                "Participant"
            ].to_numpy()

            cv = StratifiedGroupKFold(
                n_splits=N_SPLITS,
                shuffle=True,
                random_state=SEED,
            )

            fold_scores = []

            for train_idx, test_idx in cv.split(
                X,
                y,
                groups,
            ):
                model = make_pipeline(
                    SimpleImputer(
                        strategy="median"
                    ),
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=12,
                        class_weight="balanced",
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                )

                model.fit(
                    X[train_idx],
                    y[train_idx],
                )

                predictions = model.predict(
                    X[test_idx]
                )

                probabilities = model.predict_proba(
                    X[test_idx]
                )[:, 1]

                fold_scores.append({
                    "Accuracy": accuracy_score(
                        y[test_idx],
                        predictions,
                    ),
                    "Balanced_Accuracy": (
                        balanced_accuracy_score(
                            y[test_idx],
                            predictions,
                        )
                    ),
                    "F1_Weighted": f1_score(
                        y[test_idx],
                        predictions,
                        average="weighted",
                        zero_division=0,
                    ),
                    "ROC_AUC": roc_auc_score(
                        y[test_idx],
                        probabilities,
                    ),
                })

            score_df = pd.DataFrame(
                fold_scores
            )

            record = {
                "Task": task_name,
                "Modality": modality,
                "Feature_Selection": selection_name,
                "N_Features": len(features),
                "N_Participant_Phase_Rows": len(
                    participant_data
                ),
            }

            for metric in [
                "Accuracy",
                "Balanced_Accuracy",
                "F1_Weighted",
                "ROC_AUC",
            ]:
                mean_value = score_df[
                    metric
                ].mean()

                sd_value = score_df[
                    metric
                ].std()

                record[
                    f"{metric}_Mean"
                ] = mean_value

                record[
                    f"{metric}_SD"
                ] = sd_value

                record[
                    f"{metric}_Mean_SD"
                ] = (
                    f"{mean_value:.3f} "
                    f"± "
                    f"{sd_value:.3f}"
                )

            results.append(record)

            print(
                f"{modality:8s} | "
                f"{selection_name:12s} | "
                f"Features={len(features):3d} | "
                f"BA="
                f"{record['Balanced_Accuracy_Mean_SD']} | "
                f"AUC="
                f"{record['ROC_AUC_Mean_SD']}"
            )


# ================================================================
# SAVE RESULTS
# ================================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig",
)

print(
    "\nResults saved successfully to:"
)
print(OUTPUT_FILE)