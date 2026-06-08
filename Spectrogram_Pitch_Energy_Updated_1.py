import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import parselmouth

from IPython.display import Audio, display

# =====================================================
# Load Audio
# =====================================================

wav_path = "/home/sandipandhar/Music/train_hindimale_00003_Pitch_3.wav"

y, sr = librosa.load(wav_path, sr=None)

print("Audio Playback")
display(Audio(wav_path))

# =====================================================
# Parselmouth Object
# =====================================================

snd = parselmouth.Sound(wav_path)

# =====================================================
# Pitch
# =====================================================

pitch = snd.to_pitch(
    time_step=0.01,
    pitch_floor=50,
    pitch_ceiling=500
)

pitch_values = pitch.selected_array['frequency']
pitch_values[pitch_values == 0] = np.nan
pitch_times = pitch.xs()

# =====================================================
# Intensity
# =====================================================

intensity = snd.to_intensity()

intensity_values = intensity.values[0]
intensity_times = intensity.xs()

# =====================================================
# Spectrogram
# =====================================================

n_fft = 1024
hop_length = 256

D = librosa.stft(
    y,
    n_fft=n_fft,
    hop_length=hop_length
)

S_db = librosa.amplitude_to_db(
    np.abs(D),
    ref=np.max
)

# =====================================================
# PAD-VC Style RMS Energy
# =====================================================

rms_energy = librosa.feature.rms(
    y=y,
    frame_length=n_fft,
    hop_length=hop_length
)[0]

energy_times = librosa.times_like(
    rms_energy,
    sr=sr,
    hop_length=hop_length
)

# =====================================================
# Waveform
# =====================================================

plt.figure(figsize=(16,3))

librosa.display.waveshow(
    y,
    sr=sr
)

plt.title("Waveform")
plt.xlabel("Time (s)")

plt.tight_layout()
plt.show()

# =====================================================
# Spectrogram + Pitch ONLY
# =====================================================

fig, ax = plt.subplots(
    figsize=(16,6)
)

librosa.display.specshow(
    S_db,
    sr=sr,
    hop_length=hop_length,
    x_axis='time',
    y_axis='hz',
    ax=ax
)

ax.set_ylim(0,800)

ax.plot(
    pitch_times,
    pitch_values,
    color='white',
    linewidth=3,
    label='Pitch (F0)'
)

ax.set_ylabel("Frequency (Hz)")

ax.set_title(
    "Linear Spectrogram + Pitch"
)

ax.legend(
    loc='upper right'
)

plt.tight_layout()
plt.show()

# =====================================================
# Pitch Only
# =====================================================

plt.figure(figsize=(15,4))

plt.plot(
    pitch_times,
    pitch_values,
    color='blue',
    linewidth=2
)

plt.title("Pitch Contour")
plt.xlabel("Time (s)")
plt.ylabel("Pitch (Hz)")
plt.grid(True)

plt.tight_layout()
plt.show()

# =====================================================
# Intensity Only
# =====================================================

plt.figure(figsize=(15,4))

plt.plot(
    intensity_times,
    intensity_values,
    color='green',
    linewidth=2
)

plt.title("Intensity Contour (Praat)")
plt.xlabel("Time (s)")
plt.ylabel("Intensity (dB)")
plt.grid(True)

plt.tight_layout()
plt.show()

# =====================================================
# Energy Only
# =====================================================

plt.figure(figsize=(15,4))

plt.plot(
    energy_times,
    rms_energy,
    color='yellow',
    linewidth=2
)

plt.title("Energy Contour (PAD-VC Style RMS)")
plt.xlabel("Time (s)")
plt.ylabel("RMS Energy")
plt.grid(True)

plt.tight_layout()
plt.show()
