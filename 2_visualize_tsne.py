"""
Adım 2: t-SNE ile MFCC Verilerini Görselleştirme
- features.csv okunur
- t-SNE ile 2 boyuta indirgenir
- Pozitif ve negatif örnekler farklı renklerle gösterilir
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

CSV_PATH = "features.csv"

def main():
    print("features.csv yükleniyor...")
    df = pd.read_csv(CSV_PATH)

    feature_cols = [c for c in df.columns if c not in ("dosya", "etiket")]
    X = df[feature_cols].values
    y = df["etiket"].values

    print(f"Veri boyutu: {X.shape}")
    print(f"  Pozitif (Hey Pakize) : {(y==1).sum()}")
    print(f"  Negatif (Diğer)      : {(y==0).sum()}")

    # Normalizasyon
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # t-SNE
    print("t-SNE hesaplanıyor (bu biraz sürebilir)...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    X_2d = tsne.fit_transform(X_scaled)

    # Görselleştirme
    fig, ax = plt.subplots(figsize=(10, 7))

    colors = {1: "#e74c3c", 0: "#3498db"}
    labels = {1: "Hey Pakize (Pozitif)", 0: "Diğer Sesler (Negatif)"}

    for cls in [0, 1]:
        mask = y == cls
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            c=colors[cls], label=labels[cls],
            alpha=0.6, s=30, edgecolors="none"
        )

    ax.set_title("t-SNE: MFCC Özellik Uzayı\n'Hey Pakize' vs Diğer Sesler",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE Boyut 1")
    ax.set_ylabel("t-SNE Boyut 2")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("tsne_visualization.png", dpi=150)
    print("Grafik kaydedildi → tsne_visualization.png")
    plt.show()


if __name__ == "__main__":
    main()
