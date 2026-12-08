import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import gc
import random
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.signal import resample
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras import callbacks, layers, models
warnings.filterwarnings('ignore')
EDA_ROOT = Path('D:\\automate\\EDA_Windows_16Hz_60s_45sOverlap')
PPG_ROOT = Path('D:\\automate\\PPG_Windows_Native_60s_45sOverlap')
ROSTER_PATH = Path('C:\\Users\\Admin\\Downloads\\Selected_Participants_Combined_Phase_Features\\participants_145_self_report.csv')

OUT_ROOT = Path('D:\\automate\\Deep_Feature_Ranking\\All_Phases_Baseline_Top20_WindowLevel2')
OUT_ROOT.mkdir(parents=True, exist_ok=True)
PHASES = ['Baseline', '2BackPart1', '2BackPart2', '2BackWhole', 'SpeechRest']
EDA_SUFFIX = '_GSR_Skin_Conductance_CAL'
CONFIG = {'EDA': {'length': 960, 'epochs': 45, 'batch_size': 32, 'learning_rate': 0.0005}, 'PPG': {'length': 30000, 'epochs': 25, 'batch_size': 32, 'learning_rate': 0.001}}
LATENT_DIM = 32
TOP_PERCENT = 0.2
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

def load_roster():
    df = pd.read_csv(ROSTER_PATH)
    df.columns = df.columns.str.strip()
    df['Participant'] = df['Participant'].astype(str).str.strip().str.upper()
    df['SA_NSA'] = df['SA_NSA'].astype(str).str.strip().str.upper()
    df = df[df['SA_NSA'].isin(['SA', 'NSA'])].copy()
    df = df.drop_duplicates(subset='Participant')
    label_map = dict(zip(df['Participant'], (df['SA_NSA'] == 'SA').astype(int)))
    print('\n' + '=' * 80)
    print('ROSTER SUMMARY')
    print('-' * 80)
    print(f'Total Participants : {len(label_map)}')
    print(f'SA (Class 1)       : {sum(label_map.values())}')
    print(f'NSA (Class 0)      : {len(label_map) - sum(label_map.values())}')
    print('=' * 80)
    return (df, label_map)

def build_eda_cnn(latent_dim):
    inp = layers.Input(shape=(960, 1), name='eda_input')
    c1 = layers.Conv1D(16, 31, padding='same', activation='relu')(inp)
    c1 = layers.BatchNormalization()(c1)
    c2 = layers.Conv1D(16, 7, padding='same', activation='relu')(inp)
    c2 = layers.BatchNormalization()(c2)
    x = layers.concatenate([c1, c2])
    x = layers.MaxPooling1D(4)(x)
    res = layers.Conv1D(32, 15, padding='same', activation='relu')(x)
    res = layers.BatchNormalization()(res)
    res = layers.Conv1D(32, 15, padding='same')(res)
    shortcut = layers.Conv1D(32, 1, padding='same')(x)
    x = layers.add([shortcut, res])
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(4)(x)
    x = layers.Conv1D(64, 7, padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling1D()(x)
    latent = layers.Dense(latent_dim, activation='relu', name=f'latent_{latent_dim}')(x)
    out = layers.Dense(1, activation='sigmoid', name='out')(latent)
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(CONFIG['EDA']['learning_rate']), loss='binary_crossentropy', metrics=['accuracy'])
    encoder = models.Model(inputs=inp, outputs=latent)
    return (model, encoder)

def build_ppg_cnn(latent_dim):
    inp = layers.Input(shape=(30000, 1), name='ppg_input')
    x = layers.Conv1D(16, 15, strides=5, padding='same', activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(5)(x)
    res = layers.Conv1D(32, 15, padding='same', activation='relu')(x)
    res = layers.BatchNormalization()(res)
    res = layers.Conv1D(32, 15, padding='same')(res)
    shortcut = layers.Conv1D(32, 1, padding='same')(x)
    x = layers.add([shortcut, res])
    x = layers.ReLU()(x)
    x = layers.MaxPooling1D(4)(x)
    x = layers.Conv1D(48, 7, padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling1D()(x)
    latent = layers.Dense(latent_dim, activation='relu', name=f'latent_{latent_dim}')(x)
    out = layers.Dense(1, activation='sigmoid', name='out')(latent)
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(CONFIG['PPG']['learning_rate']), loss='binary_crossentropy', metrics=['accuracy'])
    encoder = models.Model(inputs=inp, outputs=latent)
    return (model, encoder)

def read_window_file(file_path, modality, participant):
    try:
        if modality == 'EDA':
            df = pd.read_csv(file_path)
            df.columns = df.columns.str.strip()
            col = f'{participant}{EDA_SUFFIX}'
            if col not in df.columns:
                return None
            x = pd.to_numeric(df[col], errors='coerce').to_numpy(dtype=np.float32)
        else:
            df = pd.read_csv(file_path, usecols=['PPG'], engine='c')
            x = pd.to_numeric(df['PPG'], errors='coerce').to_numpy(dtype=np.float32)
        x = x[np.isfinite(x)]
        target_len = CONFIG[modality]['length']
        minimum_length = 100 if modality == 'EDA' else 5000
        if len(x) < minimum_length:
            return None
        signal_std = np.std(x)
        if not np.isfinite(signal_std) or signal_std < 1e-08:
            return None
        if len(x) != target_len:
            x = resample(x, target_len).astype(np.float32)
        x = (x - np.mean(x)) / (np.std(x) + 1e-08)
        return x.astype(np.float32)
    except Exception:
        return None

def load_phase_windows(modality, phase, participants):
    root = EDA_ROOT if modality == 'EDA' else PPG_ROOT
    signals, pids, window_ids = ([], [], [])
    for participant in participants:
        phase_dir = root / str(participant).upper() / phase
        if not phase_dir.exists():
            continue
        for file_path in sorted(phase_dir.glob('*.csv')):
            x = read_window_file(file_path, modality, participant)
            if x is not None:
                signals.append(x)
                pids.append(participant)
                window_ids.append(file_path.stem)
    if not signals:
        return (np.empty((0, CONFIG[modality]['length']), dtype=np.float32), np.array([], dtype=str), np.array([], dtype=str))
    return (np.stack(signals).astype(np.float32), np.asarray(pids, dtype=str), np.asarray(window_ids, dtype=str))

def create_window_feature_table(embeddings, pids, window_ids, label_map, modality, latent_dim):
    feature_names = [f'{modality}_Feature_{i:02d}' for i in range(latent_dim)]
    df = pd.DataFrame(embeddings, columns=feature_names)
    df.insert(0, 'Window', window_ids)
    df.insert(0, 'Participant', pids)
    df['Label'] = df['Participant'].map(label_map).astype(int)
    return df

def calculate_window_weights(pids):
    counts = pd.Series(pids).value_counts()
    weights = np.asarray([1.0 / counts[pid] for pid in pids], dtype=np.float64)
    return weights * (len(weights) / weights.sum())

def rank_baseline_features(baseline_df, modality, latent_dim):
    feature_names = [c for c in baseline_df.columns if c.startswith(f'{modality}_Feature_')]
    df = baseline_df.dropna(subset=['Label']).copy()
    X = df[feature_names].to_numpy(dtype=np.float32)
    y = df['Label'].to_numpy(dtype=int)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    sample_weights = calculate_window_weights(df['Participant'].to_numpy())
    importances = []
    print(f'  Ranking Baseline features ({latent_dim}-D) using Random Forest (10 seeds)...')
    for seed in range(10):
        rf = RandomForestClassifier(n_estimators=300, class_weight='balanced', min_samples_leaf=2, random_state=seed, n_jobs=-1)
        rf.fit(X, y, sample_weight=sample_weights)
        importances.append(rf.feature_importances_)
    importances = np.asarray(importances)
    ranking_df = pd.DataFrame({'Feature': feature_names, 'Mean_Importance': importances.mean(axis=0), 'Std_Importance': importances.std(axis=0)}).sort_values('Mean_Importance', ascending=False).reset_index(drop=True)
    ranking_df['Rank'] = ranking_df.index + 1
    n_top = max(1, int(np.ceil(TOP_PERCENT * len(feature_names))))
    top20_df = ranking_df.head(n_top).copy()
    return (ranking_df, top20_df)

def encode_windows(encoder, signals, modality):
    if len(signals) == 0:
        return np.empty((0, encoder.output_shape[-1]), dtype=np.float32)
    embeddings = encoder.predict(signals[..., None], batch_size=CONFIG[modality]['batch_size'], verbose=0)
    return np.asarray(embeddings, dtype=np.float32)

def process_modality(modality, label_map):
    print('\n' + '=' * 80)
    print(f'STARTING FRESH: {modality} (32D)')
    print('=' * 80)
    participants = sorted(label_map.keys())
    dim = LATENT_DIM
    dim_dir = OUT_ROOT / f'{dim}_features_{modality}'
    dim_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n[1/3] Loading {modality} Baseline raw windows...')
    base_sig, base_pids, base_win_ids = load_phase_windows(modality, 'Baseline', participants)
    if len(base_sig) == 0:
        raise RuntimeError(f'No Baseline windows found for {modality}')
    print(f'  Loaded {len(base_sig)} Baseline windows across {len(np.unique(base_pids))} participants.')
    base_labels = np.asarray([label_map[p] for p in base_pids], dtype=np.int32)
    n_pos = int(np.sum(base_labels == 1))
    n_neg = int(np.sum(base_labels == 0))
    class_weight = {0: len(base_labels) / (2.0 * n_neg), 1: len(base_labels) / (2.0 * n_pos)}
    print(f'\n[2/3] Training fresh {modality} 1D-CNN (Latent Dim = {dim})...')
    tf.keras.backend.clear_session()
    if modality == 'EDA':
        model, encoder = build_eda_cnn(dim)
    else:
        model, encoder = build_ppg_cnn(dim)
    early_stop = callbacks.EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
    model.fit(base_sig[..., None], base_labels, epochs=CONFIG[modality]['epochs'], batch_size=CONFIG[modality]['batch_size'], class_weight=class_weight, callbacks=[early_stop], verbose=1, shuffle=True)
    model.save(dim_dir / f'Baseline_CNN_Model_{dim}D.keras')
    encoder.save(dim_dir / f'Baseline_CNN_Encoder_{dim}D.keras')
    base_emb = encode_windows(encoder, base_sig, modality)
    b_df = create_window_feature_table(base_emb, base_pids, base_win_ids, label_map, modality, dim)
    b_df.to_csv(dim_dir / f'Baseline_All_{dim}_Window_Features.csv', index=False)
    rank_df, top_df = rank_baseline_features(b_df, modality, dim)
    rank_df.to_csv(dim_dir / f'Baseline_All_Features_Ranked_{dim}D.csv', index=False)
    top_df.to_csv(dim_dir / f'Baseline_Top20_Features_{dim}D.csv', index=False)
    top_feats = top_df['Feature'].tolist()
    print(f'\n  Top-20% Selected Features ({len(top_feats)}): {top_feats}')
    b_top20 = b_df[['Participant', 'Window', 'Label'] + top_feats].copy()
    b_top20.to_csv(dim_dir / f'Baseline_Top20_Window_Features_{dim}D.csv', index=False)
    del base_sig
    gc.collect()
    print(f'\n[3/3] Extracting 32D features for all phases...')
    summary_records = []
    for phase in PHASES:
        print(f'  --- Processing Phase: {phase} ({modality}) ---')
        if phase == 'Baseline':
            p_df = b_df
        else:
            phase_sig, phase_pids, phase_win_ids = load_phase_windows(modality, phase, participants)
            if len(phase_sig) == 0:
                print(f'    Warning: No windows found for {phase}')
                continue
            phase_emb = encode_windows(encoder, phase_sig, modality)
            p_df = create_window_feature_table(phase_emb, phase_pids, phase_win_ids, label_map, modality, dim)
            del phase_sig
            gc.collect()
        p_df.to_csv(dim_dir / f'{phase}_All_{dim}_Window_Features.csv', index=False)
        p_top20 = p_df[['Participant', 'Window', 'Label'] + top_feats].copy()
        p_top20.to_csv(dim_dir / f'{phase}_Top20_Window_Features_{dim}D.csv', index=False)
        summary_records.append({'Modality': modality, 'Phase': phase, 'Latent_Dim': dim, 'Total_Windows': len(p_df), 'Participants': p_df['Participant'].nunique(), 'Top20_Features_Count': len(top_feats)})
        print(f"    Saved: {len(p_df)} windows across {p_df['Participant'].nunique()} participants")
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(OUT_ROOT / f'{modality}_32D_Summary.csv', index=False)
    tf.keras.backend.clear_session()
    return summary_df

def main():
    print('=' * 80)
    print('  32D CNN FEATURE EXTRACTION (EDA & PPG) ')
    print('=' * 80)
    _, label_map = load_roster()
    all_summaries = []
    for modality in ['EDA', 'PPG']:
        summary_df = process_modality(modality, label_map)
        all_summaries.append(summary_df)
    final_summary = pd.concat(all_summaries, ignore_index=True)
    summary_path = OUT_ROOT / 'Summary_32D_Features.csv'
    final_summary.to_csv(summary_path, index=False)
    print('\n' + '=' * 80)
    print('ALL 32D FEATURE EXTRACTION COMPLETED SUCCESSFULLY')
    print(f'Output Directory: {OUT_ROOT}')
    print(f'Summary Table:    {summary_path}')
    print('=' * 80)
if __name__ == '__main__':
    main()
