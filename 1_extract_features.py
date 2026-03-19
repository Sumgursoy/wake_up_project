"""
Adım 1: MFCC Özellik Çıkarımı ve CSV Oluşturma
- Tüm ses dosyalarından MFCC + Delta + Delta-Delta istatistikleri çıkarılır
- Her katsayı için mean/std/min/max hesaplanır (pozisyondan bağımsız)
- Veri artırma: gürültü, pitch, stretch, gain, time shift, arka plan karıştırma, kombine
- Negatif örnekler de artırılarak veri dengesi sağlanır
- Sonuç features.csv olarak kaydedilir
"""

import os
import numpy as np
import pandas as pd
import librosa
import warnings
warnings.filterwarnings("ignore")

# ── Ayarlar ──────────────────────────────────────────────────────────────────
SAMPLE_RATE   = 16000       # Hz
DURATION      = 2.5         # saniye (tüm kayıtlar bu süreye ayarlanır)
N_SAMPLES     = int(SAMPLE_RATE * DURATION)
N_MFCC        = 13          # MFCC katsayı sayısı
HOP_LENGTH    = 512         # MFCC hop length
POS_AUG       = 16          # pozitif kayıt başına artırma sayısı
NEG_AUG       = 7           # negatif kayıt başına artırma sayısı

POSITIVE_DIR  = "data/positive/Hey_Pakize_Positives"
NEGATIVE_DIR  = "data/negative/Not_Hey_Pakize"
OUTPUT_CSV    = "features.csv"
# ─────────────────────────────────────────────────────────────────────────────

# Istatistik fonksiyonlari ve toplam ozellik sayisi
STAT_NAMES = ["mean", "std", "min", "max"]
N_STATS    = len(STAT_NAMES)
N_FEATURES = N_MFCC * N_STATS * 3   # 13 * 4 * 3 = 156


def pad_or_crop(audio: np.ndarray, target_len: int) -> np.ndarray:
    """Sesi hedef uzunluğa getir: kısa ise sıfır ekle, uzun ise kes."""
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)), mode="constant")
    else:
        audio = audio[:target_len]
    return audio


def extract_mfcc(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    MFCC + Delta + Delta2 istatistikleri.
    Her katsayı için frame'ler üzerinden mean/std/min/max hesaplanır.
    13 katsayı x 4 istatistik x 3 (MFCC+Delta+Delta2) = 156 boyut
    Pozisyondan bağımsız — sesin 2.5s'nin neresinde söylendiği farketmez.
    """
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    features = []
    for matrix in [mfcc, delta, delta2]:
        features.append(np.mean(matrix, axis=1))
        features.append(np.std(matrix, axis=1))
        features.append(np.min(matrix, axis=1))
        features.append(np.max(matrix, axis=1))
    return np.concatenate(features)


def load_audio(path: str) -> np.ndarray:
    """Ses dosyasını yükle, mono yap, padding/cropping uygula."""
    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    audio = pad_or_crop(audio, N_SAMPLES)
    return audio


def load_all_audio_from_folder(folder: str) -> list:
    """Klasordeki tum wav dosyalarini yukle (bg_mix icin)."""
    audios = []
    for fname in os.listdir(folder):
        if fname.lower().endswith(".wav"):
            path = os.path.join(folder, fname)
            try:
                audios.append(load_audio(path))
            except Exception:
                pass
    return audios


# ── Veri Artırma Fonksiyonları ────────────────────────────────────────────────
def augment_noise(audio: np.ndarray, factor: float = 0.03) -> np.ndarray:
    """Beyaz gürültü ekle (%3)."""
    noise = np.random.randn(len(audio))
    return audio + factor * noise


def augment_pitch(audio: np.ndarray, n_steps: float = 2.0) -> np.ndarray:
    """Ses perdesini değiştir."""
    return librosa.effects.pitch_shift(audio, sr=SAMPLE_RATE, n_steps=n_steps)


def augment_stretch(audio: np.ndarray, rate: float = 0.9) -> np.ndarray:
    """Ses hızını değiştir, ardından tekrar padding/crop uygula."""
    stretched = librosa.effects.time_stretch(audio, rate=rate)
    return pad_or_crop(stretched, N_SAMPLES)


def augment_gain(audio: np.ndarray, gain: float = 1.5) -> np.ndarray:
    """Ses seviyesini degistir (volume scaling)."""
    return np.clip(audio * gain, -1.0, 1.0)


def augment_time_shift(audio: np.ndarray, shift_ms: float = 200) -> np.ndarray:
    """Sesi saga/sola kaydir, bos kismi sifirla."""
    shift_samples = int(SAMPLE_RATE * shift_ms / 1000)
    shifted = np.zeros_like(audio)
    if shift_samples > 0:
        shifted[shift_samples:] = audio[:-shift_samples]
    elif shift_samples < 0:
        shifted[:shift_samples] = audio[-shift_samples:]
    else:
        shifted = audio.copy()
    return shifted


def augment_bg_mix(audio: np.ndarray, neg_audio: np.ndarray, snr_db: float = 10.0) -> np.ndarray:
    """Negatif ornegi arka plan gurultusu olarak pozitif ornegin uzerine ekle."""
    sig_power = np.mean(audio ** 2) + 1e-10
    noise_power = np.mean(neg_audio ** 2) + 1e-10
    snr_linear = 10 ** (snr_db / 10)
    scale = np.sqrt(sig_power / (noise_power * snr_linear))
    mixed = audio + scale * neg_audio
    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed = mixed / peak * 0.95
    return mixed


def build_pos_augmentations(neg_audios):
    """Pozitif ornekler icin augmentation listesi olustur (bg_mix icin negatif sesler gerekli)."""
    def _random_neg():
        return neg_audios[np.random.randint(len(neg_audios))]

    return [
        # Mevcut tekli augmentasyonlar
        augment_noise,
        lambda a: augment_pitch(a, n_steps=2.0),
        lambda a: augment_pitch(a, n_steps=-2.0),
        lambda a: augment_stretch(a, rate=0.9),
        lambda a: augment_stretch(a, rate=1.1),
        # Yeni tekli augmentasyonlar
        lambda a: augment_gain(a, gain=0.5),
        lambda a: augment_gain(a, gain=1.5),
        lambda a: augment_gain(a, gain=2.0),
        lambda a: augment_time_shift(a, shift_ms=200),
        lambda a: augment_time_shift(a, shift_ms=-200),
        lambda a: augment_bg_mix(a, _random_neg(), snr_db=10),
        lambda a: augment_bg_mix(a, _random_neg(), snr_db=5),
        # Kombine augmentasyonlar
        lambda a: augment_noise(augment_pitch(a, n_steps=1.5)),
        lambda a: augment_gain(augment_pitch(a, n_steps=-1.5), gain=0.5),
        lambda a: augment_noise(augment_time_shift(a, shift_ms=150)),
        lambda a: augment_bg_mix(augment_pitch(a, n_steps=1.0), _random_neg(), snr_db=8),
    ]


NEG_AUGMENTATIONS = [
    augment_noise,
    lambda a: augment_pitch(a, n_steps=1.5),
    lambda a: augment_pitch(a, n_steps=-1.5),
    lambda a: augment_gain(a, gain=0.5),
    lambda a: augment_gain(a, gain=1.5),
    lambda a: augment_time_shift(a, shift_ms=150),
    lambda a: augment_time_shift(a, shift_ms=-150),
]
# ─────────────────────────────────────────────────────────────────────────────


def process_folder(folder: str, label: int, aug_list: list, aug_count: int) -> list:
    """Klasordeki tum .wav dosyalarini isle."""
    rows = []
    files = [f for f in os.listdir(folder) if f.lower().endswith(".wav")]
    total = len(files)

    for i, fname in enumerate(files, 1):
        path = os.path.join(folder, fname)
        print(f"  [{i}/{total}] {fname}", end="")

        try:
            audio = load_audio(path)
            features = extract_mfcc(audio)
            rows.append({"dosya": fname, **_vec_to_dict(features), "etiket": label})

            if aug_count > 0:
                for j, aug_fn in enumerate(aug_list[:aug_count]):
                    aug_audio = aug_fn(audio.copy())
                    aug_audio = pad_or_crop(aug_audio, N_SAMPLES)
                    aug_features = extract_mfcc(aug_audio)
                    aug_name = fname.replace(".wav", f"_aug{j+1}.wav")
                    rows.append({"dosya": aug_name, **_vec_to_dict(aug_features), "etiket": label})
                print(f"  +{aug_count} aug", end="")

            print()
        except Exception as e:
            print(f"  HATA: {e}")

    return rows


def _vec_to_dict(vec: np.ndarray) -> dict:
    """Istatistiksel ozellik vektorunu sozluge cevir."""
    d = {}
    names = ["MFCC", "Delta", "Delta2"]
    idx = 0
    for name in names:
        for stat in STAT_NAMES:
            for coeff in range(N_MFCC):
                d[f"{name}_{stat}_c{coeff+1}"] = vec[idx]
                idx += 1
    return d


def main():
    print("=" * 60)
    print("MFCC + Delta + Delta2 Istatistiksel Ozellik Cikarimi")
    print(f"  Ornekleme hizi : {SAMPLE_RATE} Hz")
    print(f"  Ses suresi     : {DURATION} s ({N_SAMPLES} ornek)")
    print(f"  Hop length     : {HOP_LENGTH}")
    print(f"  Istatistikler  : {STAT_NAMES}")
    print(f"  Ozellik sayisi : {N_FEATURES} / ses  (13 x 4 x 3)")
    print(f"  Pozitif aug    : {POS_AUG} | Negatif aug: {NEG_AUG}")
    print("=" * 60)

    # Negatif sesleri once yukle (bg_mix augmentation icin)
    print(f"\nNegatif sesler yukleniyor ({NEGATIVE_DIR})...")
    neg_audios = load_all_audio_from_folder(NEGATIVE_DIR)
    print(f"  {len(neg_audios)} negatif ses yuklendi.")

    # Pozitif augmentasyon listesini olustur (neg_audios gerekli)
    pos_augmentations = build_pos_augmentations(neg_audios)

    print(f"\n[POZITIF] {POSITIVE_DIR}")
    pos_rows = process_folder(POSITIVE_DIR, label=1, aug_list=pos_augmentations, aug_count=POS_AUG)

    print(f"\n[NEGATIF] {NEGATIVE_DIR}")
    neg_rows = process_folder(NEGATIVE_DIR, label=0, aug_list=NEG_AUGMENTATIONS, aug_count=NEG_AUG)

    all_rows = pos_rows + neg_rows
    df = pd.DataFrame(all_rows)
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 60)
    print(f"CSV kaydedildi -> {OUTPUT_CSV}")
    print(f"  Toplam satir      : {len(df)}")
    print(f"  Pozitif (1)       : {(df['etiket']==1).sum()}")
    print(f"  Negatif (0)       : {(df['etiket']==0).sum()}")
    print(f"  Ozellik sayisi    : {len(df.columns) - 2}")
    print("=" * 60)


if __name__ == "__main__":
    main()
