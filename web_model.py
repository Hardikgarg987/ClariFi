"""CPU inference for the bundled Dense → ReLU → Dense speech model."""
import json
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf
from scipy import fft, signal

MODELS = Path(__file__).parent / "models"
RATE, SIZE, HOP = 16000, 512, 128
WINDOW = signal.windows.hann(SIZE, sym=False)


@lru_cache(maxsize=1)
def parameters():
    with h5py.File(MODELS / "frame_model.h5", "r") as h5:
        layers = json.loads(h5.attrs["model_config"])["config"]["layers"]
        dense = [layer["config"] for layer in layers if layer["class_name"] == "Dense"]
        if [layer["activation"] for layer in dense] != ["relu", "linear"]:
            raise ValueError("Expected the two-layer ClariFi network")
        weights = []
        for layer in dense:
            name = layer["name"]
            group = h5[f"model_weights/{name}/sequential/{name}"]
            weights.extend([group["kernel"][:], group["bias"][:]])
    norm = json.loads((MODELS / "norm.json").read_text())
    return (*weights, np.float32(norm["mean"]), np.float32(norm["std"]))


def enhance_audio(source, destination):
    waveform, sr = sf.read(source, dtype="float32", always_2d=True)
    samples = waveform.mean(axis=1)
    if sr != RATE:
        samples = signal.resample_poly(samples, RATE, sr)
    if not np.all(np.isfinite(samples)):
        raise ValueError("Non-finite WAV samples")

    # Match the centered, zero-padded Hann frames used by training.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(samples, SIZE // 2), SIZE)[::HOP]
    spectrum = fft.rfft(frames * WINDOW).astype(np.complex64)
    power = np.abs(spectrum) ** 2
    db = 10 * np.log10(np.maximum(power, 1e-10))
    db = np.maximum(db, db.max() - 80)
    w1, b1, w2, b2, mean, std = parameters()
    hidden = np.maximum(((db - mean) / std) @ w1 + b1, 0)
    prediction = (hidden @ w2 + b2) * std + mean
    magnitude = np.power(10.0, prediction / 20)
    restored = fft.irfft(magnitude * np.exp(1j * np.angle(spectrum)))

    # Weighted overlap-add, followed by the same 4 kHz filter as the training pipeline.
    length = SIZE + (len(frames) - 1) * HOP
    output = np.zeros(length)
    scale = np.zeros(length)
    for i, frame in enumerate(restored):
        part = slice(i * HOP, i * HOP + SIZE)
        output[part] += frame * WINDOW
        scale[part] += WINDOW ** 2
    center = slice(SIZE // 2, -SIZE // 2)
    audio = np.clip(output[center] / scale[center], -1, 1)
    b, a = signal.butter(6, 4000, fs=RATE)
    sf.write(destination, np.clip(signal.lfilter(b, a, audio), -1, 1), RATE)
