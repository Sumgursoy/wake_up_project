"""
Adım 3: SVM Modeli Eğitimi ve Değerlendirme
- features.csv okunur (flattened MFCC, 3081 boyut)
- PCA ile boyut indirgeme (%95 varyans)
- Eğitim / Validasyon / Test olarak bölünür (%70 / %15 / %15)
- StandardScaler ile normalizasyon
- SVM (RBF kernel) eğitilir
- Precision, Recall, F1, Accuracy raporlanır
- Model, scaler ve PCA kaydedilir
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, precision_recall_curve, roc_auc_score
)

CSV_PATH    = "features.csv"
MODEL_PATH  = "wake_word_model.joblib"
SCALER_PATH = "scaler.joblib"
PCA_PATH    = "pca.joblib"

RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(CSV_PATH)
    feature_cols = [c for c in df.columns if c not in ("dosya", "etiket")]
    X = df[feature_cols].values
    y = df["etiket"].values
    return X, y


def split_data(X, y):
    """
    %70 eğitim, %15 validasyon, %15 test
    Önce %85 train+val / %15 test, sonra train+val içinden %82.4 / %17.6
    """
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, random_state=RANDOM_STATE, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=(0.15 / 0.85),
        random_state=RANDOM_STATE, stratify=y_trainval)
    return X_train, X_val, X_test, y_train, y_val, y_test


def main():
    print("=" * 60)
    print("SVM Model Eğitimi (PCA + Genişletilmiş GridSearch)")
    print("=" * 60)

    X, y = load_data()
    print(f"\nVeri seti  : {X.shape[0]} örnek, {X.shape[1]} özellik")
    print(f"  Pozitif  : {(y==1).sum()}")
    print(f"  Negatif  : {(y==0).sum()}")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(f"\nBölünme    :")
    print(f"  Eğitim     : {len(X_train)}")
    print(f"  Validasyon : {len(X_val)}")
    print(f"  Test       : {len(X_test)}")

    # Normalizasyon
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    # PCA ile boyut indirgeme (%95 varyans)
    print(f"\nPCA uygulanıyor (orijinal boyut: {X_train_s.shape[1]})...")
    pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
    X_train_s = pca.fit_transform(X_train_s)
    X_val_s   = pca.transform(X_val_s)
    X_test_s  = pca.transform(X_test_s)
    print(f"  PCA sonrası boyut: {X_train_s.shape[1]} bileşen (%95 varyans)")

    # Hiperparametre arama (genişletilmiş grid)
    print("\nHiperparametre optimizasyonu (GridSearchCV, 5-fold CV)...")
    param_grid = {
        "C":      [0.01, 0.1, 1, 10, 100, 1000],
        "gamma":  ["scale", "auto", 0.001, 0.0001, 0.00001],
        "kernel": ["rbf"],
    }
    grid_search = GridSearchCV(
        SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        param_grid, cv=5, scoring="f1", n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train_s, y_train)

    best_params = grid_search.best_params_
    print(f"\nEn iyi parametreler : {best_params}")

    model = grid_search.best_estimator_

    # Validasyon metrikleri
    y_val_pred = model.predict(X_val_s)
    print("\n── Validasyon Seti ──────────────────")
    print(classification_report(y_val, y_val_pred,
                                 target_names=["Negatif", "Pozitif"]))

    # Test metrikleri
    y_test_pred  = model.predict(X_test_s)
    y_test_proba = model.predict_proba(X_test_s)[:, 1]

    print("── Test Seti ────────────────────────")
    report = classification_report(y_test, y_test_pred,
                                    target_names=["Negatif", "Pozitif"],
                                    output_dict=True)
    print(classification_report(y_test, y_test_pred,
                                 target_names=["Negatif", "Pozitif"]))
    auc = roc_auc_score(y_test, y_test_proba)
    print(f"AUC-ROC : {auc:.4f}")

    # 5-fold çapraz doğrulama (tüm veri, PCA uygulanmış)
    X_full_s = pca.transform(scaler.transform(X))
    cv_scores = cross_val_score(model, X_full_s, y, cv=5, scoring="f1")
    print(f"\n5-Fold CV F1 : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Grafikler ─────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 5))
    gs  = gridspec.GridSpec(1, 2, figure=fig)

    # 1) Confusion Matrix
    ax1 = fig.add_subplot(gs[0])
    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Negatif", "Pozitif"])
    disp.plot(ax=ax1, colorbar=False, cmap="Blues")
    ax1.set_title("Test Seti – Karışıklık Matrisi", fontweight="bold")

    # 2) Precision-Recall Curve
    ax2 = fig.add_subplot(gs[1])
    precision, recall, _ = precision_recall_curve(y_test, y_test_proba)
    ax2.plot(recall, precision, color="#e74c3c", lw=2)
    ax2.fill_between(recall, precision, alpha=0.15, color="#e74c3c")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision – Recall Eğrisi", fontweight="bold")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("model_metrics.png", dpi=150)
    print("\nGrafik kaydedildi → model_metrics.png")

    # ── Hiperparametre Tablosu ────────────────────────────────────────────────
    print("\n── Hiperparametreler ve Sonuçlar ────")
    table = {
        "Kernel":      best_params["kernel"],
        "C":           best_params["C"],
        "Gamma":       best_params["gamma"],
        "PCA bileşen":   X_train_s.shape[1],
        "Train örnekler": len(X_train),
        "Val örnekler":   len(X_val),
        "Test örnekler":  len(X_test),
        "Test Accuracy":  f"{report['accuracy']:.4f}",
        "Precision (P)":  f"{report['Pozitif']['precision']:.4f}",
        "Recall (R)":     f"{report['Pozitif']['recall']:.4f}",
        "F1-Score":       f"{report['Pozitif']['f1-score']:.4f}",
        "AUC-ROC":        f"{auc:.4f}",
        "CV F1 (5-fold)": f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
    }
    for k, v in table.items():
        print(f"  {k:<22}: {v}")

    # Model, scaler ve PCA kaydet
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(pca,    PCA_PATH)
    print(f"\nModel kaydedildi  → {MODEL_PATH}")
    print(f"Scaler kaydedildi → {SCALER_PATH}")
    print(f"PCA kaydedildi    → {PCA_PATH}")
    print("=" * 60)

    plt.show()


if __name__ == "__main__":
    main()
