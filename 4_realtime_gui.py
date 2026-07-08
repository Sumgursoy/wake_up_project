"""
Adım 4: Gerçek Zamanlı Uyandırma Kelimesi Algılama – Tkinter Arayüzü

Çalışma mantığı:
  - Başlangıçta 2 saniye ortam gürültüsü kalibrasyonu yapılır
  - Mikrofon sürekli dinlenir (chunk chunk)
  - Konuşma algılandığında (enerji eşiği) 2.5 saniyelik kayıt yapılır
  - Kayıt modele gönderilir, tahmin yapılır
  - "Hey Pakize" algılanırsa ekran yeşil yanar
"""

import tkinter as tk
from tkinter import font as tkfont
import threading
import queue
import time
import numpy as np
import librosa
import joblib
import pyaudio
import warnings
warnings.filterwarnings("ignore")

# ── Ayarlar ──────────────────────────────────────────────────────────────────
SAMPLE_RATE    = 16000
DURATION       = 2.5          # egitimle ayni sure
N_SAMPLES      = int(SAMPLE_RATE * DURATION)
N_MFCC         = 13
HOP_LENGTH     = 512          # MFCC hop length (egitimle ayni)
CHUNK          = 1024         # PyAudio tampon boyutu
THRESHOLD      = 0.60         # Pozitif olasılık eşiği
CALIBRATION_S  = 2.0          # Kalibrasyon suresi (saniye)
COOLDOWN_S     = 2.0          # Algılama sonrası bekleme süresi (saniye)
CONSEC_CHUNKS  = 3            # Kayıt başlatmak için ardışık yüksek enerjili chunk sayısı

MODEL_PATH     = "wake_word_model.joblib"
SCALER_PATH    = "scaler.joblib"
PCA_PATH       = "pca.joblib"
# ─────────────────────────────────────────────────────────────────────────────


def extract_mfcc(audio: np.ndarray) -> np.ndarray:
    """MFCC + Delta + Delta2 istatistikleri = 156 boyutlu ozellik vektoru."""
    y = audio.astype(np.float32)
    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    features = []
    for matrix in [mfcc, delta, delta2]:
        features.append(np.mean(matrix, axis=1))
        features.append(np.std(matrix, axis=1))
        features.append(np.min(matrix, axis=1))
        features.append(np.max(matrix, axis=1))
    return np.concatenate(features)


class WakeWordDetector:
    """Arka planda mikrofon dinleyen ve kuyruğa sonuç atan sınıf."""

    def __init__(self, result_queue: queue.Queue):
        self.queue         = result_queue
        self.running       = False
        self.energy_thresh = None  # dinamik olarak kalibre edilecek
        self.model         = joblib.load(MODEL_PATH)
        self.scaler        = joblib.load(SCALER_PATH)
        self.pca           = joblib.load(PCA_PATH)
        self.cooldown_until = 0.0
        print("Model, scaler ve PCA yüklendi.")

    def start(self):
        self.running = True
        self.cooldown_until = 0.0
        threading.Thread(target=self._listen_loop, daemon=True).start()

    def stop(self):
        self.running = False

    def _calibrate_energy(self, stream):
        """Ilk birkac saniye ortam gurultusunden esik degeri hesapla."""
        print("Ortam gürültüsü kalibrasyonu (2 saniye)...")
        self.queue.put(-1.0)  # UI'a kalibrasyon mesaji

        energies = []
        n_chunks = int(CALIBRATION_S * SAMPLE_RATE / CHUNK)
        for _ in range(n_chunks):
            raw = stream.read(CHUNK, exception_on_overflow=False)
            chunk_audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            energies.append(np.sqrt(np.mean(chunk_audio ** 2)))

        mean_energy = np.mean(energies)
        std_energy = np.std(energies)
        # Eşiği daha hassas yapmak için çarpanı 3.0'dan 1.5'e düşürdük
        self.energy_thresh = mean_energy + 1.5 * std_energy
        self.energy_thresh = max(self.energy_thresh, 0.005)
        print(f"Kalibrasyon tamamlandı: eşik = {self.energy_thresh:.5f} "
              f"(ortalama={mean_energy:.5f}, std={std_energy:.5f})")

    def _record_fixed(self, stream, first_chunk: np.ndarray) -> np.ndarray:
        """Tetikleyen chunk dahil 2.5 saniyelik ses kaydet."""
        frames = [first_chunk]
        remaining_samples = N_SAMPLES - len(first_chunk)
        remaining_chunks = int(np.ceil(remaining_samples / CHUNK))

        for _ in range(remaining_chunks):
            if not self.running:
                break
            raw = stream.read(CHUNK, exception_on_overflow=False)
            chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            frames.append(chunk)

        audio = np.concatenate(frames)
        # Tam 2.5s'ye ayarla
        if len(audio) < N_SAMPLES:
            audio = np.pad(audio, (0, N_SAMPLES - len(audio)))
        else:
            audio = audio[:N_SAMPLES]
        return audio

    def _listen_loop(self):
        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK,
        )

        # Dinamik energy threshold kalibrasyonu
        self._calibrate_energy(stream)
        print("Mikrofon dinleniyor...")
        consecutive = 0  # ardışık yüksek enerjili chunk sayacı

        while self.running:
            try:
                # Chunk oku
                raw = stream.read(CHUNK, exception_on_overflow=False)
                chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

                # Cooldown süresindeyse atla
                if time.time() < self.cooldown_until:
                    consecutive = 0
                    continue

                # Enerji kontrolü
                chunk_energy = np.sqrt(np.mean(chunk ** 2))
                if chunk_energy < self.energy_thresh:
                    consecutive = 0
                    continue

                # Ardışık chunk kontrolü (rastgele spike'ları filtrele)
                consecutive += 1
                if consecutive < CONSEC_CHUNKS:
                    continue

                # Ses algılandı → 2.5 saniye kaydet
                consecutive = 0
                print(f"  Ses algılandı (enerji={chunk_energy:.4f}), kayıt yapılıyor...")
                audio = self._record_fixed(stream, chunk)

                # Tahmin yap
                features = extract_mfcc(audio).reshape(1, -1)
                features_s = self.scaler.transform(features)
                features_s = self.pca.transform(features_s)
                prob = self.model.predict_proba(features_s)[0][1]

                print(f"  Olasılık: {prob:.3f}")
                self.queue.put(prob)

                # Eşik aşıldıysa cooldown başlat
                if prob >= THRESHOLD:
                    print(f"  >>> HEY PAKİZE ALGILANDI! (cooldown {COOLDOWN_S}s)")
                    self.cooldown_until = time.time() + COOLDOWN_S

            except Exception as e:
                import traceback
                print(f"Dinleme hatası: {e}")
                traceback.print_exc()
                time.sleep(0.1)

        stream.stop_stream()
        stream.close()
        pa.terminate()


class WakeWordApp(tk.Tk):
    """Ana Tkinter arayüzü."""

    IDLE_BG    = "#2c3e50"
    WAKE_BG    = "#27ae60"
    IDLE_FG    = "#ecf0f1"
    WAKE_FG    = "#ffffff"
    IDLE_MSG   = "Dinleniyor..."
    WAKE_MSG   = "Hey Pakize algılandı!"
    CALIB_MSG  = "Kalibrasyon yapılıyor..."
    WAKE_HOLD  = 2.0   # kaç saniye yeşil kalsın

    def __init__(self):
        super().__init__()
        self.title("Hey Pakize – Uyandırma Sistemi")
        self.geometry("500x340")
        self.resizable(False, False)
        self.configure(bg=self.IDLE_BG)

        self._build_ui()

        self.result_q  = queue.Queue()
        self.detector  = WakeWordDetector(self.result_q)
        self.wake_until = 0.0

        self.detector.start()
        self._poll()

    # ── UI kurulumu ───────────────────────────────────────────────────────────
    def _build_ui(self):
        big_font   = tkfont.Font(family="Helvetica", size=26, weight="bold")
        small_font = tkfont.Font(family="Helvetica", size=12)
        mono_font  = tkfont.Font(family="Courier",   size=11)

        self.status_label = tk.Label(
            self, text=self.CALIB_MSG, font=big_font,
            bg=self.IDLE_BG, fg=self.IDLE_FG, wraplength=460
        )
        self.status_label.pack(expand=True)

        self.prob_label = tk.Label(
            self, text="Olasılık: —", font=small_font,
            bg=self.IDLE_BG, fg="#bdc3c7"
        )
        self.prob_label.pack(pady=(0, 6))

        # Olasılık bar
        bar_frame = tk.Frame(self, bg=self.IDLE_BG)
        bar_frame.pack(fill="x", padx=40, pady=(0, 10))
        self.bar_bg = tk.Frame(bar_frame, bg="#1a252f", height=18)
        self.bar_bg.pack(fill="x")
        self.bar_fg = tk.Frame(self.bar_bg, bg="#3498db", height=18, width=0)
        self.bar_fg.place(x=0, y=0, relheight=1)

        self.threshold_label = tk.Label(
            self, text=f"Eşik değeri: {THRESHOLD:.2f}",
            font=mono_font, bg=self.IDLE_BG, fg="#7f8c8d"
        )
        self.threshold_label.pack(pady=(0, 14))

        btn_frame = tk.Frame(self, bg=self.IDLE_BG)
        btn_frame.pack(pady=(0, 16))
        tk.Button(
            btn_frame, text="Durdur", command=self._toggle,
            font=small_font, bg="#e74c3c", fg="white",
            relief="flat", padx=18, pady=6
        ).pack(side="left", padx=8)
        tk.Button(
            btn_frame, text="Çıkış", command=self._quit,
            font=small_font, bg="#7f8c8d", fg="white",
            relief="flat", padx=18, pady=6
        ).pack(side="left", padx=8)

        self.running = True

    # ── Polling döngüsü ───────────────────────────────────────────────────────
    def _poll(self):
        """Tkinter olay döngüsünde kuyruğu kontrol et."""
        try:
            while True:
                prob = self.result_q.get_nowait()
                if prob == -1.0:
                    self.status_label.config(text=self.CALIB_MSG)
                else:
                    self._update_ui(prob)
        except queue.Empty:
            pass

        now = time.time()
        if now < self.wake_until:
            self._set_state("wake")
        else:
            self._set_state("idle")

        self.after(100, self._poll)

    def _update_ui(self, prob: float):
        self.prob_label.config(text=f"Olasılık: {prob:.3f}")

        bar_width = int(self.bar_bg.winfo_width() * prob)
        color = "#27ae60" if prob >= THRESHOLD else "#3498db"
        self.bar_fg.config(bg=color, width=max(bar_width, 0))

        if prob >= THRESHOLD:
            self.wake_until = time.time() + self.WAKE_HOLD

    def _set_state(self, state: str):
        if state == "wake":
            self.configure(bg=self.WAKE_BG)
            self.status_label.config(
                text=self.WAKE_MSG, bg=self.WAKE_BG, fg=self.WAKE_FG)
            self.prob_label.config(bg=self.WAKE_BG)
            self.threshold_label.config(bg=self.WAKE_BG)
        else:
            self.configure(bg=self.IDLE_BG)
            self.status_label.config(
                text=self.IDLE_MSG, bg=self.IDLE_BG, fg=self.IDLE_FG)
            self.prob_label.config(bg=self.IDLE_BG)
            self.threshold_label.config(bg=self.IDLE_BG)

    # ── Buton işlemleri ───────────────────────────────────────────────────────
    def _toggle(self):
        if self.running:
            self.detector.stop()
            self.running = False
            self.status_label.config(text="Duraklatıldı")
            for w in self.winfo_children():
                if isinstance(w, tk.Frame):
                    for b in w.winfo_children():
                        if isinstance(b, tk.Button) and b.cget("text") == "Durdur":
                            b.config(text="Başlat")
        else:
            self.detector.start()
            self.running = True
            self.status_label.config(text=self.IDLE_MSG)
            for w in self.winfo_children():
                if isinstance(w, tk.Frame):
                    for b in w.winfo_children():
                        if isinstance(b, tk.Button) and b.cget("text") == "Başlat":
                            b.config(text="Durdur")

    def _quit(self):
        self.detector.stop()
        self.destroy()


if __name__ == "__main__":
    try:
        app = WakeWordApp()
        app.mainloop()
    except Exception as e:
        print(f"HATA: {e}")
        import traceback
        traceback.print_exc()
