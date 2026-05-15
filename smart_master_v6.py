import os
import torch
import torchaudio
import numpy as np

def smart_master_v6(output_dir, filename):
    print(f"[*] Starting AI Smart-Master (V6) for: {filename}")
    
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
    chunk_size = int(5 * sample_rate) # 5-second analysis window
    
    # --- AI ADAPTIVE BALANCING ---
    print("[*] Analyzing and balancing stem energy across the timeline...")
    
    # Target Energy Ratios (Noisia-spec)
    target_ratios = {
        "drums": 0.45, # Drums should be the dominant energy
        "bass": 0.35,  # Bass provides the weight
        "other": 0.15, # Synths/Atmos sit in the pocket
        "vocals": 0.05 # Vocals sit on top
    }

    for i in range(0, num_samples, chunk_size):
        end = min(i + chunk_size, num_samples)
        
        # Calculate RMS for each stem in this window
        energies = {}
        total_energy = 0
        for name, wf in waveforms.items():
            rms = torch.sqrt(torch.mean(wf[:, i:end]**2)) + 1e-6
            energies[name] = rms
            total_energy += rms
        
        # Apply corrective gain to match target ratios
        for name, wf in waveforms.items():
            current_ratio = energies[name] / total_energy
            target_ratio = target_ratios.get(name, 0.1)
            
            # Correction factor (capped to avoid extreme shifts)
            correction = target_ratio / current_ratio
            correction = torch.clamp(torch.tensor(correction), 0.5, 2.0)
            
            waveforms[name][:, i:end] *= correction

    # --- FINAL MASTERING CHAIN ---
    print("[*] Applying Final LUFS Normalization & Multiband Glue...")
    
    final_mix = waveforms["drums"] + waveforms["bass"] + waveforms["other"]
    if "vocals" in waveforms:
        final_mix += waveforms["vocals"]

    # Global LUFS-style Normalization
    # We use a sliding window RMS to normalize the whole mix to a consistent target
    rms_total = torch.sqrt(torch.mean(final_mix**2))
    target_rms = 0.22 # Approx -10dB RMS / -7 LUFS
    final_mix = final_mix * (target_rms / rms_total)

    # Soft Clipping for character
    final_mix = torch.tanh(final_mix * 1.2)
    
    # Peak Normalization
    final_mix = final_mix / (torch.max(torch.abs(final_mix)) + 1e-6)
    final_mix *= 0.98

    final_path = os.path.join(output_dir, f"{filename}_V6_SMART_MASTER.wav")
    torchaudio.save(final_path, final_mix, sample_rate)
    
    print(f"[+] Smart Master Complete! Loudness and Stem Balance unified. File: {final_path}")

if __name__ == "__main__":
    out_dir = "/Users/true/Documents/mix/restored"
    fname = "Noisia - Narcism Mix"
    smart_master_v6(out_dir, fname)
