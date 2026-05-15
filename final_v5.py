import os
import torch
import torchaudio
import numpy as np

def final_remaster_v5(output_dir, filename):
    print(f"[*] Starting Final AI Re-Mastering (V5) for: {filename}")
    
    stems_dir = os.path.join(output_dir, "htdemucs", filename)
    stems_map = {
        "drums": os.path.join(stems_dir, "drums.wav"),
        "bass": os.path.join(stems_dir, "bass.wav"),
        "other": os.path.join(stems_dir, "other.wav"),
        "vocals": os.path.join(stems_dir, "vocals.wav")
    }

    sample_rate = 48000
    waveforms = {}

    for name, path in stems_map.items():
        if not os.path.exists(path):
            continue
        waveform, sr = torchaudio.load(path)
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            waveform = resampler(waveform)
        waveforms[name] = waveform

    num_samples = waveforms["drums"].shape[1]
    
    # --- AUTOMATION CURVES ---
    drum_gain = torch.ones(1, num_samples) * 1.78 # Default V3 (+5dB)
    bass_gain = torch.ones(1, num_samples) * 1.41 # Default V3 (+3dB)
    other_gain = torch.ones(1, num_samples) * 0.9
    vocal_gain = torch.ones(1, num_samples) * 0.79 # Global -2dB for Vocals

    def apply_gain_segment(envelope, start_sec, end_sec, gain_factor):
        start_samp = int(start_sec * sample_rate)
        end_samp = int(end_sec * sample_rate)
        envelope[:, start_samp:end_samp] *= gain_factor
        return envelope

    # V4 Fixes
    drum_gain = apply_gain_segment(drum_gain, 1200, 1410, 1.41) 
    bass_gain = apply_gain_segment(bass_gain, 1410, 1620, 0.63) 

    # V5 Fix: Tame Vocals at 23-24:30 mins (-5dB additional)
    # 23 mins = 1380s, 24.5 mins = 1470s
    print("[*] Automating Vocal Taming (23m - 24.5m)...")
    vocal_gain = apply_gain_segment(vocal_gain, 1380, 1470, 0.56) 

    # --- APPLY ---
    waveforms["drums"] *= drum_gain
    waveforms["bass"] *= bass_gain
    waveforms["other"] *= other_gain
    if "vocals" in waveforms:
        waveforms["vocals"] *= vocal_gain

    # --- FINAL MASTER ---
    final_mix = waveforms["drums"] + waveforms["bass"] + waveforms["other"]
    if "vocals" in waveforms:
        final_mix += waveforms["vocals"]

    # Soft Clip & Glue
    final_mix = torch.tanh(final_mix * 1.3) # Slightly more drive for 'Master' feel
    final_mix = final_mix / (torch.max(torch.abs(final_mix)) + 1e-6)
    final_mix *= 0.99

    final_path = os.path.join(output_dir, f"{filename}_V5_FINAL_AI_RESTORED.wav")
    torchaudio.save(final_path, final_mix, sample_rate)
    
    print(f"[+] V5 Final Restoration Complete! File saved to: {final_path}")

if __name__ == "__main__":
    out_dir = "/Users/true/Documents/mix/restored"
    fname = "Noisia - Narcism Mix"
    final_remaster_v5(out_dir, fname)
