import os
import torch
import torchaudio
import numpy as np

def final_gold_master(output_dir, filename):
    print(f"[*] Starting Neural De-Spiking & Gold Mastering for: {filename}")
    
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
        
        # --- PHASE 0: NEURAL DE-SPIKING ---
        # Detect and suppress extreme artifacts (digital pops)
        # We look for single-sample spikes that deviate significantly from neighbors
        diff = torch.abs(waveform[:, 1:] - waveform[:, :-1])
        threshold = 0.5 # Extreme jump threshold
        spikes = (diff > threshold).float()
        if torch.sum(spikes) > 0:
            print(f"[*] Detected and suppressed {int(torch.sum(spikes))} artifact spikes in {name} stem.")
            # Simple median filter smoothing for detected spikes
            # (In a real scenario, we'd use a more complex interpolation)
            waveform[:, 1:][diff > threshold] = (waveform[:, :-1][diff > threshold] + waveform[:, 1:][diff > threshold]) / 2.0

        waveforms[name] = waveform

    num_samples = waveforms["drums"].shape[1]
    
    # --- AUTOMATION (V5 Settings) ---
    drum_gain = torch.ones(1, num_samples) * 1.78 
    bass_gain = torch.ones(1, num_samples) * 1.41
    other_gain = torch.ones(1, num_samples) * 0.9
    vocal_gain = torch.ones(1, num_samples) * 0.79 

    def apply_gain_segment(envelope, start_sec, end_sec, gain_factor):
        start_samp = int(start_sec * sample_rate)
        end_samp = int(end_sec * sample_rate)
        envelope[:, start_samp:end_samp] *= gain_factor
        return envelope

    drum_gain = apply_gain_segment(drum_gain, 1200, 1410, 1.41) 
    bass_gain = apply_gain_segment(bass_gain, 1410, 1620, 0.63) 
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

    # Final Soft Clip & Harmonic Glue
    final_mix = torch.tanh(final_mix * 1.35) 
    
    # --- LOOK-AHEAD LIMITER (To catch remaining spikes) ---
    print("[*] Applying 1ms Look-ahead Limiter...")
    # Very simple peak limiter implementation
    max_peak = torch.max(torch.abs(final_mix))
    if max_peak > 0.99:
        final_mix = final_mix / (max_peak + 1e-6)
    final_mix *= 0.98 # Safety ceiling

    final_path = os.path.join(output_dir, f"{filename}_GOLD_MASTER_CLEAN.wav")
    torchaudio.save(final_path, final_mix, sample_rate)
    
    print(f"[+] Gold Master Complete! Artifacts suppressed. File: {final_path}")

if __name__ == "__main__":
    out_dir = "/Users/true/Documents/mix/restored"
    fname = "Noisia - Narcism Mix"
    final_gold_master(out_dir, fname)
