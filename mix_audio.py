import json
import os
import subprocess
import sys
import wave

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(BASE_DIR, "pylibs")):
    sys.path.insert(0, os.path.join(BASE_DIR, "pylibs"))

import numpy as np
import imageio_ffmpeg

with open(os.path.join(BASE_DIR, "timeline.json"), "r", encoding="utf-8") as f:
    TIMELINE = json.load(f)

SR = 44100
TOTAL_DUR = TIMELINE["total_duration"]
N_SAMPLES = int(TOTAL_DUR * SR)


def synth_ambient_bgm() -> str:
    """Synthesize a warm, subtle, documentary-style ambient pad + gentle harmonic pulses."""
    t = np.linspace(0, TOTAL_DUR, N_SAMPLES, dtype=np.float32)

    # Chord progression in D major / B minor (warm, contemplative science feel)
    # Frequencies (Hz):
    chords = [
        [146.83, 220.00, 293.66, 369.99],  # Dmaj (D3, A3, D4, F#4)
        [123.47, 185.00, 246.94, 369.99],  # Bm   (B2, F#3, B3, F#4)
        [196.00, 246.94, 293.66, 369.99],  # Gmaj7(G3, B3, D4, F#4)
        [164.81, 220.00, 277.18, 329.63],  # A6/A (E3, A3, C#4, E4)
    ]
    chord_dur = 8.0
    left = np.zeros(N_SAMPLES, dtype=np.float32)
    right = np.zeros(N_SAMPLES, dtype=np.float32)

    # Smooth overlapping pad chords
    num_blocks = int(np.ceil(TOTAL_DUR / chord_dur)) + 1
    for i in range(num_blocks):
        c_freqs = chords[i % len(chords)]
        start_s = int(max(0, (i * chord_dur - 1.2)) * SR)
        end_s = int(min(TOTAL_DUR, ((i + 1) * chord_dur + 1.2)) * SR)
        if start_s >= end_s:
            continue
        seg_t = t[start_s:end_s]
        local_t = seg_t - (i * chord_dur)
        # Raised-cosine crossfade envelope
        env = np.ones_like(local_t)
        fade_in = (local_t < 1.2)
        env[fade_in] = 0.5 * (1 - np.cos(np.pi * np.clip((local_t[fade_in] + 1.2) / 2.4, 0, 1)))
        fade_out = (local_t > chord_dur - 1.2)
        env[fade_out] *= 0.5 * (1 + np.cos(np.pi * np.clip((local_t[fade_out] - (chord_dur - 1.2)) / 2.4, 0, 1)))

        pad_l = np.zeros_like(local_t)
        pad_r = np.zeros_like(local_t)
        for k, freq in enumerate(c_freqs):
            # Slight stereo detune for lushness
            amp = 0.18 if k == 0 else 0.11
            pad_l += amp * (np.sin(2 * np.pi * (freq * 0.9992) * seg_t) + 0.15 * np.sin(2 * np.pi * (freq * 2.0) * seg_t))
            pad_r += amp * (np.sin(2 * np.pi * (freq * 1.0008) * seg_t) + 0.15 * np.sin(2 * np.pi * (freq * 2.0) * seg_t))

        left[start_s:end_s] += pad_l * env
        right[start_s:end_s] += pad_r * env

    # Subtle crystalline bell arpeggio notes (very soft, spaced every 2.0s)
    arp_notes = [587.33, 659.25, 739.99, 880.00, 739.99, 587.33, 493.88, 554.37]
    for idx, onset in enumerate(np.arange(1.0, TOTAL_DUR - 2.5, 2.0)):
        f0 = arp_notes[idx % len(arp_notes)]
        s0 = int(onset * SR)
        dur_n = int(min(2.6, TOTAL_DUR - onset) * SR)
        if dur_n <= 0:
            continue
        nt = np.linspace(0, dur_n / SR, dur_n, dtype=np.float32)
        n_env = np.exp(-nt * 2.4) * np.minimum(1.0, nt / 0.02)
        tone = 0.055 * n_env * (np.sin(2 * np.pi * f0 * nt) + 0.2 * np.sin(2 * np.pi * 2 * f0 * nt))
        pan = 0.35 if (idx % 2 == 0) else 0.65
        left[s0:s0 + dur_n] += tone * (1.0 - pan)
        right[s0:s0 + dur_n] += tone * pan

    # Gentle slow breathing LFO + global fade-in/out
    lfo = 0.88 + 0.12 * np.sin(2 * np.pi * 0.08 * t)
    global_env = np.ones_like(t)
    fi = int(1.5 * SR)
    fo = int(3.0 * SR)
    global_env[:fi] = np.linspace(0, 1, fi)
    global_env[-fo:] = np.linspace(1, 0, fo)

    left = left * lfo * global_env
    right = right * lfo * global_env

    # Normalize softly so BGM sits nicely in background
    peak = max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6)
    gain = 0.14 / peak
    stereo = np.stack([left * gain, right * gain], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    bgm_wav = os.path.join(BASE_DIR, "audio", "bgm.wav")
    with wave.open(bgm_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return bgm_wav


def mix_master(bgm_wav: str) -> str:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_m4a = os.path.join(BASE_DIR, "audio", "master_audio.m4a")

    cmd = [ffmpeg, "-y", "-i", bgm_wav]
    filter_parts = []
    mix_inputs = ["[0:a]"]

    for idx, seg in enumerate(TIMELINE["segments"], start=1):
        cmd.extend(["-i", seg["file"]])
        delay_ms = int(round(seg["start"] * 1000))
        filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms},volume=1.15[a{idx}]")
        mix_inputs.append(f"[a{idx}]")

    n_in = len(mix_inputs)
    filter_parts.append(
        f"{''.join(mix_inputs)}amix=inputs={n_in}:duration=first:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.95[outa]"
    )
    filter_complex = ";".join(filter_parts)

    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[outa]",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        out_m4a,
    ])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg audio mix failed:\n{r.stderr[-1000:]}")
    print("Master audio ready:", out_m4a)
    return out_m4a


if __name__ == "__main__":
    bgm = synth_ambient_bgm()
    mix_master(bgm)
