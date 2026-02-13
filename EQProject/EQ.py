import wave
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import signal

# =========================================================
# 1) CONFIGURATION
# =========================================================
FILENAME = "Tearz.wav"
START_SEC = 0
DURATION_SEC = 10

# Analysis (controls smoothness of spectrum)
NFFT = 2048
HOP = 512

# Animation (controls smoothness of GIF playback)
FPS = 50

# Plot ranges
MIN_FREQ = 20
MAX_FREQ = 20000
DB_FLOOR = -90  # spectra displayed as 0..90 (+dB scale)

# Filter (Butterworth LPF)
LPF_CUTOFF_HZ = 1200.0
LPF_ORDER = 4

OUT_GIF = "overlay_eq.gif"


# =========================================================
# 2) INPUT + SNIPPET EXTRACTION
# =========================================================
def load_wav_mono_16bit(path: str):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sw != 2:
        raise ValueError("Expected 16-bit PCM WAV (sampwidth=2).")

    x = np.frombuffer(frames, dtype=np.int16).astype(np.float32)

    if ch == 2:
        x = x.reshape(-1, 2).mean(axis=1)  # stereo -> mono

    x /= max(1.0, np.max(np.abs(x)))  # normalise to [-1, 1]
    return x, sr


def extract_snippet(x: np.ndarray, sr: int, start_sec: float, dur_sec: float):
    s = int(start_sec * sr)
    e = int((start_sec + dur_sec) * sr)
    if s < 0 or e > len(x) or e <= s:
        raise ValueError("Snippet range out of bounds.")
    seg = x[s:e].copy()
    seg -= np.mean(seg)  # DC removal
    return seg


# =========================================================
# 3) FILTER DESIGN + FILTERING
# =========================================================
def butter_lpf(sr: int, cutoff_hz: float, order: int):
    wn = cutoff_hz / (sr / 2)
    return signal.butter(order, wn, btype="low", output="ba")


# =========================================================
# 4) TIME–FREQUENCY ANALYSIS (STFT -> +dB)
# =========================================================
def stft_plus_db(x: np.ndarray, sr: int):
    f, t, Z = signal.stft(
        x, fs=sr, window="hann",
        nperseg=NFFT, noverlap=NFFT - HOP, nfft=NFFT,
        padded=False, boundary=None
    )
    mag = np.abs(Z) + 1e-12
    ref = np.max(mag)
    db = 20 * np.log10(mag / ref + 1e-12)           # [-inf..0]
    db = np.clip(db, DB_FLOOR, 0) + abs(DB_FLOOR)   # [0..abs(DB_FLOOR)]
    return f, t, db


def filter_curve_db(b, a, sr: int, freqs_hz: np.ndarray):
    w = 2 * np.pi * freqs_hz / sr
    _, h = signal.freqz(b, a, worN=w)
    curve = 20 * np.log10(np.abs(h) + 1e-12)
    return np.clip(curve, -60, 6)  # for display only


# =========================================================
# 5) VISUALISATION + EXPORT (overlay + animated GIF)
# =========================================================
def save_overlay_gif(freqs, stft_times, Sd, Sw, eq_curve, out_gif: str, fps: int):
    n_stft = Sd.shape[1]
    if n_stft < 2:
        raise ValueError("STFT returned <2 frames. Increase DURATION or reduce NFFT/HOP.")

    # Target output frames (this controls GIF length)
    n_out = int(round(fps * DURATION_SEC))
    n_out = max(2, n_out)

    # Exact animation timeline for labels and for picking frames
    frame_times = np.linspace(0, DURATION_SEC, n_out, endpoint=False)

    # Map each animation time to the nearest STFT frame (repeats are allowed!)
    idxs = np.searchsorted(stft_times, frame_times, side="left")
    idxs = np.clip(idxs, 0, n_stft - 1)

    # GIF delay (50 FPS => 20 ms; GIFs like 10 ms steps)
    dur_ms = round(1000 / fps)

    fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)

    (line_dry,) = ax.semilogx(freqs, Sd[:, 0], color="tab:blue", alpha=0.4, linewidth=1.0)
    (line_wet,) = ax.semilogx(freqs, Sw[:, 0], color="tab:red", linewidth=1.0)

    ax.set_xlim(MIN_FREQ, MAX_FREQ)
    ax.set_ylim(0, abs(DB_FLOOR))
    ax.set_xscale("log")
    ax.set_xticks([100, 1000, 10000])
    ax.set_xticklabels(["100", "1k", "10k"])
    ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (+dB scale)")
    ax.grid(True, which="both", alpha=0.25)

    time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, va="top")

    ax2 = ax.twinx()
    ax2.semilogx(freqs, eq_curve, color="black", linewidth=1.0)
    ax2.set_ylabel("Filter gain (dB)")
    ax2.set_ylim(-60, 6)

    fig.canvas.draw()  # initialise renderer

    pil_frames = []
    for i, k in enumerate(idxs):
        line_dry.set_ydata(Sd[:, k])
        line_wet.set_ydata(Sw[:, k])

        # Counter based on animation timeline (always correct)
        time_text.set_text(f"t = {START_SEC + frame_times[i]:.2f}s")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
        rgb = rgba[:, :, :3].copy()

        im = Image.fromarray(rgb, mode="RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
        pil_frames.append(im)

    plt.close(fig)

    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=dur_ms,
        loop=0,
        optimize=False,
        disposal=2
    )

    print(f"✅ Saved {out_gif}: {len(pil_frames)} frames @ {dur_ms} ms (≈ {len(pil_frames)*dur_ms/1000:.2f}s)")



def main():
    x, sr = load_wav_mono_16bit(FILENAME)
    dry = extract_snippet(x, sr, START_SEC, DURATION_SEC)

    b, a = butter_lpf(sr, LPF_CUTOFF_HZ, LPF_ORDER)
    wet = signal.lfilter(b, a, dry)

    f, t, Sd = stft_plus_db(dry, sr)
    _, _, Sw = stft_plus_db(wet, sr)

    fmask = (f >= MIN_FREQ) & (f <= MAX_FREQ)
    f2 = f[fmask]
    Sd2 = Sd[fmask, :]
    Sw2 = Sw[fmask, :]

    eq = filter_curve_db(b, a, sr, f2)

    save_overlay_gif(f2, t, Sd2, Sw2, eq, OUT_GIF, FPS)


if __name__ == "__main__":
    main()
