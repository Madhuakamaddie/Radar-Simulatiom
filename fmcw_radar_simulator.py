import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Change if needed: 'Qt5Agg' or 'Agg' (for no GUI)
import matplotlib.pyplot as plt
from numpy import hamming  # Use numpy's hamming window

# === RADAR PARAMETERS ===
c = 3e8                    # Speed of light (m/s)
fc = 77e9                  # Carrier frequency (Hz)
lambda_c = c / fc
B = 200e6                  # Bandwidth (Hz)
T_chirp = 50e-6            # Chirp duration (s)
S = B / T_chirp            # Chirp slope (Hz/s)
Fs = 2e6                   # Sampling frequency (Hz)
Ns = int(Fs * T_chirp)     # Samples per chirp
Nc = 128                   # Number of chirps in a frame

# === TARGET PARAMETERS ===
R_target = 100             # Target range (m)
v_target = 30              # Velocity (m/s)
tau = 2 * R_target / c     # Time delay
fd = 2 * v_target / lambda_c  # Doppler frequency

# === TIME AXES ===
t = np.arange(0, Ns) / Fs                  # Fast time
frame_time = np.arange(0, Nc) * T_chirp    # Slow time

# === SIGNALS (TX, RX, BEAT) ===
beat_all = np.zeros((Nc, Ns))

for i in range(Nc):
    t_delayed = t - tau
    doppler_phase = 2 * np.pi * fd * frame_time[i]
    tx = np.cos(2 * np.pi * (fc * t + (S / 2) * t**2))
    rx = np.cos(2 * np.pi * ((fc + fd) * t_delayed + (S / 2) * t_delayed**2 + doppler_phase))
    beat = tx * rx
    beat_all[i, :] = beat

# === WINDOWING + 2D FFT ===
window2d = np.outer(hamming(Nc), hamming(Ns))
beat_windowed = beat_all * window2d
fft2d = np.fft.fft2(beat_windowed)
fft2d_shifted = np.fft.fftshift(np.abs(fft2d))

# === AXES (RANGE & VELOCITY) ===
range_res = c / (2 * B)
max_range = range_res * Ns
velocity_res = lambda_c / (2 * Nc * T_chirp)
max_velocity = velocity_res * Nc / 2

ranges = np.linspace(0, max_range, Ns)
velocities = np.linspace(-max_velocity, max_velocity, Nc)

# === FIND TARGET PEAK ===
peak_idx = np.unravel_index(np.argmax(fft2d_shifted), fft2d_shifted.shape)
peak_range = ranges[peak_idx[1]]
peak_velocity = velocities[peak_idx[0]]

# === PLOT RANGE-DOPPLER MAP WITH ENHANCEMENTS ===
plt.figure(figsize=(12, 6))
plt.imshow(
    fft2d_shifted,
    extent=[ranges[0], ranges[-1], velocities[0], velocities[-1]],
    aspect='auto',
    origin='lower',
    cmap='plasma'  # Options: 'hot', 'inferno', 'plasma', 'viridis'
)
plt.colorbar(label='Signal Magnitude', shrink=0.85, pad=0.02)

# Add labels and title
plt.title("🛰️ FMCW Radar - Range-Doppler Map", fontsize=16, weight='bold')
plt.xlabel("📏 Range (meters)", fontsize=13)
plt.ylabel("💨 Velocity (m/s)", fontsize=13)
plt.grid(True, linestyle='--', alpha=0.6)

# Highlight detected target
plt.scatter(peak_range, peak_velocity, s=80, c='cyan', edgecolors='black', label='Detected Target')
plt.text(peak_range + 5, peak_velocity + 2,
         f"{peak_range:.1f} m, {peak_velocity:.1f} m/s",
         fontsize=10, color='white', bbox=dict(facecolor='black', alpha=0.6))

plt.legend(loc='upper right', fontsize=10)
plt.tight_layout()
plt.show()
