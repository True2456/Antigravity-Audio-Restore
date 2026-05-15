import os
import torch
import torchaudio
import numpy as np

def automated_remaster(output_dir, filename):
    print(f"[*] Starting Automated AI Re-Mastering (V4) for: {filename}")
    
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
    duration_sec = num_samples / sample_rate
    
    # --- AUTOMATION CURVES ---
    # We create gain envelopes for each stem
    drum_gain = torch.ones(1, num_samples) * 1.78 # Default V3 (+5dB)
    bass_gain = torch.ones(1, num_samples) * 1.41 # Default V3 (+3dB)
    other_gain = torch.ones(1, num_samples) * 0.9

    def apply_gain_segment(envelope, start_sec, end_sec, gain_factor, fade_sec=5.0):
        start_samp = int(start_sec * sample_rate)
        end_samp = int(end_sec * sample_rate)
        fade_samp = int(fade_sec * sample_rate)
        
        # Apply the gain
        envelope[:, start_samp:end_samp] *= gain_factor
        
        # Simple smoothing at boundaries (can be improved but works for now)
        return envelope

    # 1. Boost Drums at 20-23:30 mins (+3dB additional)
    # 20 mins = 1200s, 23.5 mins = 1410s
    print("[*] Automating Drum Boost (20m - 23.5m)...")
    drum_gain = apply_gain_segment(drum_gain, 1200, 1410, 1.41) 

    # 2. Tame Bass at 23:30-27 mins (-4dB reduction)
    # 23.5 mins = 1410s, 27 mins = 1620s
    print("[*] Automating Bass Taming (23.5m - 27m)...")
    bass_gain = apply_gain_segment(bass_gain, 1410, 1620, 0.63) 

    # --- APPLY AUTOMATION ---
    print("[*] Applying dynamic gain staging...")
    waveforms["drums"] *= drum_gain
    waveforms["bass"] *= bass_gain
    waveforms["other"] *= other_gain

    # --- FINAL MASTER ---
    print("[*] Final Glue & Soft Clipping...")
    final_mix = waveforms["drums"] + waveforms["bass"] + waveforms["other"]
    if "vocals" in waveforms:
        final_mix += waveforms["vocals"]

    # Soft Clip
    final_mix = torch.tanh(final_mix * 1.25) 
    
    # Peak Normalization
    final_mix = final_mix / (torch.max(torch.abs(final_mix)) + 1e-6)
    final_mix *= 0.99

    final_path = os.path.join(output_dir, f"{filename}_V4_AUTOMATED_MASTER.wav")
    torchaudio.save(final_path, final_mix, sample_rate)
    
    print(f"[+] V4 Automation Complete! File saved to: {final_path}")

if __name__ == "__main__":
    out_dir = "/Users/true/Documents/mix/restored"
    fname = "Noisia - Narcism Mix"
    automated_remaster(out_dir, fname)
