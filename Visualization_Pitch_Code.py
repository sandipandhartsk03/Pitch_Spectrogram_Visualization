import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import parselmouth

# =====================================================
# Load Audio
# =====================================================

wav_path = "/home/sandipandhar/Music/train_hindimale_00003_Pitch_3.wav"

y, sr = librosa.load(wav_path, sr=None)

# =====================================================
# Pitch Extraction using Parselmouth
# =====================================================

snd = parselmouth.Sound(wav_path)

pitch = snd.to_pitch(
    time_step=0.01,
    pitch_floor=50,
    pitch_ceiling=500
)

pitch_values = pitch.selected_array['frequency']
pitch_values[pitch_values == 0] = np.nan

pitch_times = pitch.xs()

# =====================================================
# Linear Spectrogram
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
# Mel Spectrogram
# =====================================================

# mel = librosa.feature.melspectrogram(
#     y=y,
#     sr=sr,
#     n_fft=n_fft,
#     hop_length=hop_length,
#     n_mels=80
# )


mel = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_fft=n_fft,
    hop_length=hop_length,
    n_mels=80,
    fmin=0,
    fmax=1000
)


mel_db = librosa.power_to_db(
    mel,
    ref=np.max
)

# =====================================================
# Plot
# =====================================================

fig, ax = plt.subplots(
    3,
    1,
    figsize=(14,10)
)

# -----------------------------------------------------
# Waveform
# -----------------------------------------------------

librosa.display.waveshow(
    y,
    sr=sr,
    ax=ax[0]
)

ax[0].set_title("Waveform")

# -----------------------------------------------------
# Linear Spectrogram + Pitch
# -----------------------------------------------------

img1 = librosa.display.specshow(
    S_db,
    sr=sr,
    hop_length=hop_length,
    x_axis='time',
    y_axis='hz',
    ax=ax[1]
)

ax[1].plot(
    pitch_times,
    pitch_values,
    color='white',
    linewidth=2,
    label='Pitch (F0)'
)

ax[1].set_ylim(0,800)

ax[1].set_title(
    "Linear Spectrogram + Pitch"
)

ax[1].legend()

# -----------------------------------------------------
# Mel Spectrogram + Pitch
# -----------------------------------------------------

# img2 = librosa.display.specshow(
#     mel_db,
#     sr=sr,
#     hop_length=hop_length,
#     x_axis='time',
#     y_axis='mel',
#     ax=ax[2]
# )


# -----------------------------------------------------
# Mel Spectrogram + Pitch
# -----------------------------------------------------

img2 = librosa.display.specshow(
    mel_db,
    sr=sr,
    hop_length=hop_length,
    x_axis='time',
    y_axis='hz',      # IMPORTANT
    fmax=1000,
    ax=ax[2]
)

ax[2].plot(
    pitch_times,
    pitch_values,
    color='white',
    linewidth=3,
    label='F0'
)

ax[2].plot(
    pitch_times,
    2*pitch_values,
    'r--',
    linewidth=1.5,
    label='2F0'
)

ax[2].plot(
    pitch_times,
    3*pitch_values,
    'g--',
    linewidth=1.5,
    label='3F0'
)

ax[2].plot(
    pitch_times,
    4*pitch_values,
    'y--',
    linewidth=1.5,
    label='4F0'
)

ax[2].plot(
    pitch_times,
    5*pitch_values,
    'c--',
    linewidth=1.5,
    label='5F0'
)

ax[2].set_ylim(0,1000)

ax[2].set_title(
    "Mel Spectrogram + Harmonics"
)

ax[2].legend()



#
# Convert pitch Hz -> Mel
#

# pitch_mel = librosa.hz_to_mel(
#     pitch_values
# )

# ax[2].plot(
#     pitch_times,
#     pitch_mel,
#     color='white',
#     linewidth=2,
#     label='Pitch (F0)'
# )

ax[2].set_title(
    "Mel Spectrogram + Pitch"
)

ax[2].legend()

plt.tight_layout()
plt.show()


# ======================================
# Pitch Only
# ======================================

plt.figure(figsize=(14,4))

plt.plot(
    pitch_times,
    pitch_values,
    linewidth=2
)

plt.xlabel("Time (s)")
plt.ylabel("Pitch (Hz)")
plt.title("Pitch Contour (Parselmouth)")
plt.grid(True)

plt.show()
