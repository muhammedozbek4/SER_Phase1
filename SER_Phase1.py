import os
import numpy as np
import librosa
import warnings
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

# ── Optional heavy hitters (install with: pip install xgboost lightgbm) ──────
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[UYARI] XGBoost bulunamadı. pip install xgboost ile kurabilirsiniz.")

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# KONFİGÜRASYON
# ─────────────────────────────────────────────────────────────────────────────
DATASET_DIR   = r"C:\Users\PC\OneDrive\Desktop\Dataset"
SAMPLE_RATE   = 22050
DURATION      = 5
RANDOM_STATE  = 42

# ─────────────────────────────────────────────────────────────────────────────
# ÖZELLİK ÇIKARIMI  (Feature Extraction)
# ─────────────────────────────────────────────────────────────────────────────
def extract_features(file_path: str) -> np.ndarray | None:
    """
    Extracts a rich, assignment-compliant feature vector:
      • MFCC (40 coeff)  → mean + std
      • Delta-MFCC        → mean + std   [temporal dynamics]
      • Delta²-MFCC       → mean + std   [temporal dynamics]
      • Spectral Contrast → mean + std
      • Chroma CENS       → mean + std
      • ZCR               → mean + std   [time-domain]
      • RMS Energy        → mean + std   [time-domain / Energy]
      • Spectral Rolloff  → mean + std   [frequency-domain]
      • Pitch / F0 (pyin) → mean + std   [frequency-domain, NEW]
    """
    try:
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
        y, _  = librosa.effects.trim(y)

        # Reject very short clips
        if len(y) < sr * 0.5:
            return None

        features = []

        # ── Harmonic / Percussive separation ─────────────────────────────────
        y_harmonic, _ = librosa.effects.hpss(y)

        # ── 1. MFCC (40) + Δ + ΔΔ ────────────────────────────────────────────
        mfccs  = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        d_mfcc = librosa.feature.delta(mfccs)         # first derivative
        d2_mfcc= librosa.feature.delta(mfccs, order=2)# second derivative

        for mat in (mfccs, d_mfcc, d2_mfcc):
            features.extend(np.mean(mat, axis=1))
            features.extend(np.std(mat,  axis=1))

        # ── 2. Spectral Contrast ──────────────────────────────────────────────
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features.extend(np.mean(contrast, axis=1))
        features.extend(np.std(contrast,  axis=1))

        # ── 3. Chroma CENS (harmonic component) ──────────────────────────────
        chroma = librosa.feature.chroma_cens(y=y_harmonic, sr=sr)
        features.extend(np.mean(chroma, axis=1))
        features.extend(np.std(chroma,  axis=1))

        # ── 4. Time-domain features ───────────────────────────────────────────
        zcr     = librosa.feature.zero_crossing_rate(y)
        rms     = librosa.feature.rms(y=y)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

        for feat in (zcr, rms, rolloff):
            features.append(np.mean(feat))
            features.append(np.std(feat))

        # ── 5. Pitch / F0 using pYIN  (ASSIGNMENT REQUIREMENT) ───────────────
        #    pyin returns (f0, voiced_flag, voiced_prob)
        #    Unvoiced frames → NaN; we ignore them for statistics.
        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz('C2'),   # ~65 Hz  — lowest expected pitch
            fmax=librosa.note_to_hz('C7'),   # ~2093 Hz — highest expected pitch
            sr=sr
        )
        f0_voiced = f0[voiced_flag]          # keep only voiced frames
        if len(f0_voiced) > 0:
            pitch_mean = float(np.mean(f0_voiced))
            pitch_std  = float(np.std(f0_voiced))
        else:
            pitch_mean, pitch_std = 0.0, 0.0

        features.append(pitch_mean)
        features.append(pitch_std)

        return np.array(features, dtype=np.float32)

    except Exception as e:
        print(f"  [HATA] {file_path}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# ÖZELLİK ADI ÜRETİCİ  (Feature Name Generator — for importance reporting)
# ─────────────────────────────────────────────────────────────────────────────
def build_feature_names() -> list[str]:
    names = []
    for prefix in ("MFCC", "Delta_MFCC", "Delta2_MFCC"):
        for i in range(40):
            names += [f"{prefix}_{i+1}_mean", f"{prefix}_{i+1}_std"]
    for i in range(7):  # spectral_contrast default bands
        names += [f"SpectralContrast_{i+1}_mean", f"SpectralContrast_{i+1}_std"]
    for i in range(12):
        names += [f"Chroma_{i+1}_mean", f"Chroma_{i+1}_std"]
    for feat in ("ZCR", "RMS", "Rolloff"):
        names += [f"{feat}_mean", f"{feat}_std"]
    names += ["Pitch_mean", "Pitch_std"]
    return names


# ─────────────────────────────────────────────────────────────────────────────
# ÖZELLİK ÖNEMİ RAPORU  (Feature Importance Report)
# ─────────────────────────────────────────────────────────────────────────────
def report_feature_importance(model, feature_names: list[str], top_n: int = 10):
    """Prints and saves a bar chart of the top-N most important features."""
    importances = model.feature_importances_
    idx_sorted  = np.argsort(importances)[::-1]

    print(f"\n{'─'*55}")
    print(f" TOP {top_n} MOST IMPORTANT FEATURES FOR EMOTION RECOGNITION")
    print(f"{'─'*55}")
    for rank, i in enumerate(idx_sorted[:top_n], 1):
        name = feature_names[i] if i < len(feature_names) else f"Feature_{i}"
        print(f"  {rank:>2}. {name:<35} {importances[i]:.4f}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    top_names  = [feature_names[i] if i < len(feature_names) else f"F{i}" for i in idx_sorted[:top_n]]
    top_values = importances[idx_sorted[:top_n]]
    ax.barh(top_names[::-1], top_values[::-1], color='steelblue')
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)")
    plt.tight_layout()
    plt.savefig("feature_importance_report.png", dpi=150)
    print(f"\n[BİLGİ] Özellik önemi grafiği kaydedildi → feature_importance_report.png")


# ─────────────────────────────────────────────────────────────────────────────
# ANA ÇALIŞTIRICI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── 1. Veri yükleme ───────────────────────────────────────────────────────
    X_list, y_list = [], []
    emotions = sorted([
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ])

    print(f"[İŞLEM] {len(emotions)} sınıf için özellikler çıkarılıyor...")
    for emo in emotions:
        emo_path = os.path.join(DATASET_DIR, emo)
        files = [f for f in os.listdir(emo_path) if f.lower().endswith(('.wav', '.mp3'))]
        print(f"  > {emo} ({len(files)} dosya) işleniyor...")
        for fname in files:
            feat = extract_features(os.path.join(emo_path, fname))
            if feat is not None:
                X_list.append(feat)
                y_list.append(emo)

    X = np.array(X_list)
    y = np.array(y_list)
    print(f"\n[VERİ] Toplam örnek: {len(X)}  |  Özellik sayısı: {X.shape[1]}")
    feature_names = build_feature_names()

    # ── 2. Kodlama & Bölme ───────────────────────────────────────────────────
    le    = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, stratify=y_enc, random_state=RANDOM_STATE
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # ── 3. Modeller ──────────────────────────────────────────────────────────
    print("\n[MODEL] Modeller eğitiliyor...\n")

    # --- A) Random Forest (tuned) -------------------------------------------
    rf = RandomForestClassifier(
        n_estimators=700,
        max_features='log2',
        min_samples_leaf=2,
        class_weight='balanced',
        n_jobs=-1,
        random_state=RANDOM_STATE
    )
    rf.fit(X_train, y_train)
    acc_rf = accuracy_score(y_test, rf.predict(X_test))
    print(f"  Random Forest Accuracy  : %{acc_rf*100:.2f}")

    # --- B) SVM (RBF kernel) ------------------------------------------------
    svm = SVC(
        kernel='rbf',
        C=10,
        gamma='scale',
        class_weight='balanced',
        probability=True,
        random_state=RANDOM_STATE
    )
    svm.fit(X_train, y_train)
    acc_svm = accuracy_score(y_test, svm.predict(X_test))
    print(f"  SVM (RBF) Accuracy       : %{acc_svm*100:.2f}")

    # --- C) XGBoost (if available) ------------------------------------------
    if XGBOOST_AVAILABLE:
        n_classes = len(np.unique(y_enc))
        xgb = XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric='mlogloss',
            objective='multi:softmax' if n_classes > 2 else 'binary:logistic',
            num_class=n_classes if n_classes > 2 else None,
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
        xgb.fit(X_train, y_train)
        acc_xgb = accuracy_score(y_test, xgb.predict(X_test))
        print(f"  XGBoost Accuracy         : %{acc_xgb*100:.2f}")

    # --- D) Soft-Voting Ensemble --------------------------------------------
    estimators = [('rf', rf), ('svm', svm)]
    if XGBOOST_AVAILABLE:
        estimators.append(('xgb', xgb))

    ensemble = VotingClassifier(estimators=estimators, voting='soft', n_jobs=-1)
    ensemble.fit(X_train, y_train)
    acc_ens = accuracy_score(y_test, ensemble.predict(X_test))
    print(f"\n  ► Ensemble (Soft Voting) : %{acc_ens*100:.2f}  ◄  (final model)")

    # ── 4. Sonuç Özeti ────────────────────────────────────────────────────────
    print(f"\n{'═'*50}")
    print(f"  BEST TEST ACCURACY  :  %{max(acc_rf, acc_svm, (acc_xgb if XGBOOST_AVAILABLE else 0), acc_ens)*100:.2f}")
    print(f"  ENSEMBLE ACCURACY   :  %{acc_ens*100:.2f}")
    print(f"{'═'*50}")

    # ── 5. Özellik Önemi Raporu (Random Forest üzerinden) ────────────────────
    report_feature_importance(rf, feature_names, top_n=10)

    # ── 6. Confusion Matrix (Ensemble) ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(18, 14))
    ConfusionMatrixDisplay.from_estimator(
        ensemble, X_test, y_test,
        display_labels=le.classes_,
        cmap='Blues', ax=ax,
        xticks_rotation='vertical'
    )
    plt.title(f"Ensemble Model — Confusion Matrix  (Acc: %{acc_ens*100:.2f})")
    plt.tight_layout()
    plt.savefig("final_performance_report.png", dpi=150)
    print("[BİLGİ] Confusion matrix kaydedildi → final_performance_report.png")
