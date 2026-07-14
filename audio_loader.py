import librosa
import numpy as np

SAMPLE_RATE = 22050


def load_audio(path, sr=SAMPLE_RATE):
    wave, _ = librosa.load(path, sr=sr, mono=True)
    return wave


def get_duration(wave, sr=SAMPLE_RATE):
    return len(wave) / sr


def normalize_volume(wave):
    peak = np.max(np.abs(wave))
    if peak == 0:
        return wave
    return wave / peak


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python audio_loader.py <path_to_audio_file>")
        sys.exit(1)

    path = sys.argv[1]
    wave = normalize_volume(load_audio(path))

    print(f"Loaded: {path}")
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print(f"Samples: {len(wave)}")
    print(f"Duration: {get_duration(wave):.2f} seconds")
    print(f"Max amplitude after normalize: {np.max(np.abs(wave)):.3f}")