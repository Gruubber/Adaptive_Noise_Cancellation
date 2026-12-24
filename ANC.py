
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as write_wav
import matplotlib.pyplot as plt


def lms_filter(
    x: np.ndarray, d: np.ndarray, num_taps: int, mu: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_samples = len(x)
    w = np.zeros(num_taps, dtype=np.float64)
    x_buf = np.zeros(num_taps, dtype=np.float64)
    y = np.zeros(n_samples, dtype=np.float64)
    e = np.zeros(n_samples, dtype=np.float64)
    w_hist = np.zeros((n_samples, num_taps), dtype=np.float64)

    for n in range(n_samples):
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x[n]
        y[n] = np.dot(w, x_buf)
        e[n] = d[n] - y[n]
        w += mu * e[n] * x_buf
        w_hist[n] = w

    return y, e, w, w_hist


def nlms_filter(
    x: np.ndarray,
    d: np.ndarray,
    num_taps: int,
    mu_tilde: float,
    eps: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_samples = len(x)
    w = np.zeros(num_taps, dtype=np.float64)
    x_buf = np.zeros(num_taps, dtype=np.float64)
    y = np.zeros(n_samples, dtype=np.float64)
    e = np.zeros(n_samples, dtype=np.float64)
    w_hist = np.zeros((n_samples, num_taps), dtype=np.float64)

    for n in range(n_samples):
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x[n]
        y[n] = np.dot(w, x_buf)
        e[n] = d[n] - y[n]
        norm_sq = np.dot(x_buf, x_buf) + eps
        w += (mu_tilde / norm_sq) * e[n] * x_buf
        w_hist[n] = w

    return y, e, w, w_hist


def record_voice(duration_sec: float = 4.0, fs: int = 16000) -> np.ndarray:
    print(f"Recording for {duration_sec:.1f}s at {fs} Hz — speak now...")
    audio = sd.rec(int(duration_sec * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    print("Recording finished.")
    return audio.flatten().astype(np.float64)


def play_audio(signal: np.ndarray, fs: int, label: str, gain: float = 0.9) -> None:
    peak = np.max(np.abs(signal))
    out = signal if peak <= 1.0 else (signal / peak) * gain
    out = np.clip(out, -1.0, 1.0).astype(np.float32)
    print(f"Playing: {label}")
    sd.play(out, samplerate=fs)
    sd.wait()


def save_wav(path: str, signal: np.ndarray, fs: int) -> None:
    clipped = np.clip(signal, -1.0, 1.0)
    write_wav(path, fs, (clipped * 32767.0).astype(np.int16))


def moving_average_db(err_signal: np.ndarray, win_size: int = 256) -> np.ndarray:
    power = err_signal ** 2
    kernel = np.ones(win_size, dtype=np.float64) / win_size
    smooth_power = np.convolve(power, kernel, mode="same") + 1e-12
    return 10.0 * np.log10(smooth_power)


def plot_results(
    t: np.ndarray,
    s_clean: np.ndarray,
    d_noisy: np.ndarray,
    e_lms: np.ndarray,
    e_nlms: np.ndarray,
    w_lms: np.ndarray,
    w_nlms: np.ndarray,
    w_lms_hist: np.ndarray,
    w_nlms_hist: np.ndarray,
    h_true: np.ndarray,
) -> None:
    # Figure 1: Time-domain waveforms
    fig1, axes1 = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    signals = [
        (s_clean, "Clean Recorded Voice s[n]", "tab:blue"),
        (d_noisy, "Noisy Primary Signal d[n] = s[n] + v[n]", "tab:red"),
        (e_lms, "LMS Output e_lms[n]", "tab:orange"),
        (e_nlms, "NLMS Output e_nlms[n]", "tab:green"),
    ]
    for ax, (sig, title, color) in zip(axes1, signals):
        ax.plot(t, sig, color=color, linewidth=0.7)
        ax.set_ylabel("Amplitude")
        ax.set_title(title, fontsize=10)
        ax.grid(True, alpha=0.3)

    axes1[-1].set_xlabel("Time (s)")
    fig1.tight_layout()

    # Figure 2: Convergence & Weight Estimation
    fig2, axes2 = plt.subplots(2, 2, figsize=(11, 7))

    # Residual noise power (e[n] - s_clean[n]) in dB
    noise_in_db = moving_average_db(d_noisy - s_clean)
    noise_lms_db = moving_average_db(e_lms - s_clean)
    noise_nlms_db = moving_average_db(e_nlms - s_clean)

    ax_conv = axes2[0, 0]
    ax_conv.plot(t, noise_in_db, label="Unfiltered Noise", color="tab:red", alpha=0.8)
    ax_conv.plot(t, noise_lms_db, label="LMS Residual Noise", color="tab:orange")
    ax_conv.plot(t, noise_nlms_db, label="NLMS Residual Noise", color="tab:green")
    ax_conv.set_title("Residual Noise Power Over Time")
    ax_conv.set_xlabel("Time (s)")
    ax_conv.set_ylabel("Power (dB)")
    ax_conv.legend()
    ax_conv.grid(True, alpha=0.3)

    # Final learned taps vs true channel
    ax_taps = axes2[0, 1]
    tap_idx = np.arange(len(h_true))
    width = 0.25
    ax_taps.bar(tap_idx - width, h_true, width=width, label="h_true", color="tab:gray")
    ax_taps.bar(tap_idx, w_lms, width=width, label="LMS w", color="tab:orange")
    ax_taps.bar(tap_idx + width, w_nlms, width=width, label="NLMS w", color="tab:green")
    ax_taps.set_title("Final FIR Weights vs. True Channel")
    ax_taps.set_xlabel("Tap Index")
    ax_taps.set_ylabel("Weight Value")
    ax_taps.set_xticks(tap_idx)
    ax_taps.legend()
    ax_taps.grid(True, alpha=0.3)

    # LMS weight trajectories
    ax_wlms = axes2[1, 0]
    for k in range(w_lms_hist.shape[1]):
        ax_wlms.plot(t, w_lms_hist[:, k], label=f"w[{k}]")
    ax_wlms.set_title("LMS Weight Convergence")
    ax_wlms.set_xlabel("Time (s)")
    ax_wlms.set_ylabel("Weight")
    ax_wlms.legend(fontsize=8)
    ax_wlms.grid(True, alpha=0.3)

    # NLMS weight trajectories
    ax_wnlms = axes2[1, 1]
    for k in range(w_nlms_hist.shape[1]):
        ax_wnlms.plot(t, w_nlms_hist[:, k], label=f"w[{k}]")
    ax_wnlms.set_title("NLMS Weight Convergence")
    ax_wnlms.set_xlabel("Time (s)")
    ax_wnlms.set_ylabel("Weight")
    ax_wnlms.legend(fontsize=8)
    ax_wnlms.grid(True, alpha=0.3)

    fig2.tight_layout()
    plt.show()


def main() -> None:
    fs = 16000
    duration_sec = 5.0
    rng = np.random.default_rng(42)

    s_clean = record_voice(duration_sec=duration_sec, fs=fs)
    n_samples = len(s_clean)
    t = np.arange(n_samples) / fs

    white = rng.standard_normal(n_samples)
    b_lp = np.array([0.25, 0.35, 0.25, 0.15])
    x = np.convolve(white, b_lp, mode="same") * 0.1

    h_true = np.array([0.5, -0.32, 0.21, -0.13, 0.08, 0.2, -2.3])
    noise_at_primary = np.convolve(x, h_true, mode="full")[:n_samples]
    d_noisy = s_clean + noise_at_primary

    num_taps = len(h_true)
    est_px = np.mean(x ** 2) + 1e-12
    mu_lms = 0.1 / (num_taps * est_px)
    mu_tilde_nlms = 0.15

    _, e_lms, w_lms, w_lms_hist = lms_filter(x, d_noisy, num_taps=num_taps, mu=mu_lms)
    _, e_nlms, w_nlms, w_nlms_hist = nlms_filter(
        x, d_noisy, num_taps=num_taps, mu_tilde=mu_tilde_nlms
    )

    save_wav("voice_clean.wav", s_clean, fs)
    save_wav("voice_noisy.wav", d_noisy, fs)
    save_wav("voice_nlms.wav", e_nlms, fs)
    save_wav("voice_lms.wav", e_lms,fs)

    #play_audio(s_clean, fs, "1) Original recorded voice")
    #play_audio(d_noisy, fs, "2) Voice + added noise (d[n])")
    #play_audio(e_lms, fs, "3) LMS output e[n]")
    #play_audio(e_nlms, fs, "4) NLMS output e[n]")

    plot_results(
        t=t,
        s_clean=s_clean,
        d_noisy=d_noisy,
        e_lms=e_lms,
        e_nlms=e_nlms,
        w_lms=w_lms,
        w_nlms=w_nlms,
        w_lms_hist=w_lms_hist,
        w_nlms_hist=w_nlms_hist,
        h_true=h_true,
    )


if __name__ == "__main__":
    main()

"""
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write as write_wav
import matplotlib.pyplot as plt

def lms_filter(
        x, d, num_taps, mu
):

    n_samples = len(x)
    w = np.zeros(num_taps, dtype=np.float64)
    x_buf = np.zeros(num_taps, dtype=np.float64)
    y = np.zeros(n_samples, dtype=np.float64)
    e = np.zeros(n_samples, dtype=np.float64)
    w_hist = np.zeros((n_samples, num_taps), dtype=np.float64)

    for n in range(n_samples):
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x[n]
        y[n] = np.dot(w, x_buf)
        e[n] = d[n] - y[n]
        w += mu * e[n] * x_buf
        w_hist[n] = w

    return y, e, w, w_hist


def nlms_filter(
    x,
    d,
    num_taps,
    mu_tilde: float,
    eps: float = 0.1,
):
    n_samples = len(x)
    w = np.zeros(num_taps, dtype=np.float64)
    x_buf = np.zeros(num_taps, dtype=np.float64)
    y = np.zeros(n_samples, dtype=np.float64)
    e = np.zeros(n_samples, dtype=np.float64)
    w_hist = np.zeros((n_samples, num_taps), dtype=np.float64)

    for n in range(n_samples):
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x[n]
        y[n] = np.dot(w, x_buf)
        e[n] = d[n] - y[n]
        norm_sq = np.dot(x_buf, x_buf) + eps
        w += (mu_tilde / norm_sq) * e[n] * x_buf
        w_hist[n] = w

    return y, e, w, w_hist


def record_voice(duration_sec: float = 18.0, fs: int = 16000) -> np.ndarray:
    print(f"Recording for {duration_sec:.1f}s at {fs} Hz — speak now...")
    audio = sd.rec(int(duration_sec * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    print("Recording finished.")
    return audio.flatten().astype(np.float64)


def play_audio(signal: np.ndarray, fs: int, label: str, gain: float = 0.9) -> None:
    peak = np.max(np.abs(signal))
    out = signal if peak <= 1.0 else (signal / peak) * gain
    out = np.clip(out, -1.0, 1.0).astype(np.float32)
    print(f"Playing: {label}")
    sd.play(out, samplerate=fs)
    sd.wait()


def save_wav(path: str, signal: np.ndarray, fs: int) -> None:
    clipped = np.clip(signal, -1.0, 1.0)
    write_wav(path, fs, (clipped * 32767.0).astype(np.int16))


def moving_average_db(err_signal: np.ndarray, win_size: int = 256) -> np.ndarray:
    power = err_signal ** 2
    kernel = np.ones(win_size, dtype=np.float64) / win_size
    smooth_power = np.convolve(power, kernel, mode="same") + 1e-12
    return 10.0 * np.log10(smooth_power)


def plot_results(t, s_clean, d_noisy, e_lms, e_nlms):
    # Create Figure 1 for waveforms
    plt.figure(figsize=(10, 8))

    plt.subplot(4, 1, 1)
    plt.plot(t, s_clean, color="tab:blue")
    plt.title("1. Clean Voice s[n]")
    plt.grid(True)

    plt.subplot(4, 1, 2)
    plt.plot(t, d_noisy, color="tab:red")
    plt.title("2. Noisy Signal d[n] (Voice + Noise)")
    plt.grid(True)

    plt.subplot(4, 1, 3)
    plt.plot(t, e_lms, color="tab:orange")
    plt.title("3. LMS Output e[n] (Cleaned)")
    plt.grid(True)

    plt.subplot(4, 1, 4)
    plt.plot(t, e_nlms, color="tab:green")
    plt.title("4. NLMS Output e[n] (Cleaned)")
    plt.xlabel("Time (seconds)")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


def main() -> None:
    fs = 16000
    duration_sec = 5.0
    rng = np.random.default_rng(42)

    s_clean = record_voice(duration_sec=duration_sec, fs=fs)
    n_samples = len(s_clean)
    t = np.arange(n_samples) / fs

    white = rng.standard_normal(n_samples)
    b_lp = np.array([0.25, 0.35, 0.25, 0.15])
    x = np.convolve(white, b_lp, mode="same") * 0.1

    h_true = np.array([0.5, -0.32, 0.21, -0.13, 0.08, -0.05, 0.03, -0.02])
    noise_at_primary = np.convolve(x, h_true, mode="full")[:n_samples]
    d_noisy = s_clean + noise_at_primary

    num_taps = 16
    est_px = np.mean(x ** 2) + 1e-12
    mu_lms = 0.1 / (num_taps * est_px)
    mu_tilde_nlms = 0.15

    _, e_lms, w_lms, w_lms_hist = lms_filter(x, d_noisy, num_taps=num_taps, mu=mu_lms)
    _, e_nlms, w_nlms, w_nlms_hist = nlms_filter(
        x, d_noisy, num_taps=num_taps, mu_tilde=mu_tilde_nlms
    )

    save_wav("voice_clean.wav", s_clean, fs)
    save_wav("voice_noisy.wav", d_noisy, fs)
    save_wav("voice_nlms.wav", e_nlms, fs)
    save_wav("voice_lms.wav", e_lms,fs)

    #play_audio(s_clean, fs, "1) Original recorded voice")
    #play_audio(d_noisy, fs, "2) Voice + added noise (d[n])")
    #play_audio(e_lms, fs, "3) LMS output e[n]")
    #play_audio(e_nlms, fs, "4) NLMS output e[n]")

    plot_results(
        t=t,
        s_clean=s_clean,
        d_noisy=d_noisy,
        e_lms=e_lms,
        e_nlms=e_nlms,
       
    )


if __name__ == "__main__":
    main()
"""