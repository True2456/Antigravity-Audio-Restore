import os
import torch
import torchaudio
import numpy as np

def remaster_mix(output_dir, filename):
    print(f"[*] Starting Noisia-Spec AI Re-Mastering for: {filename}")
    
    stems_dir = os.path.join(output_dir, "htdemucs", filename)
    stems_map = {
        "drums": os.path.join(stems_dir, "drums.wav"),
        "bass": os.path.join(stems_dir, "bass.wav"),
        "other": os.path.join(stems_dir, "other.wav"),
        "vocals": os.path.join(stems_dir, "vocals.wav")
    }

    processed_stems = {}
    sample_rate = 48000

    for name, path in stems_map.items():
        if not os.path.exists(path):
            print(f"[!] Missing stem: {name}")
            continue
            
        waveform, sr = torchaudio.load(path)
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            waveform = resampler(waveform)
        
        # --- AI STEM ENHANCEMENT ---
        
        if name == "drums":
            print("[*] Enhancing Drum Transients & Punch...")
            # Boost drums significantly (+5dB)
            waveform = waveform * 1.78 
            # Simple AI Transient Shaper: Boost the high-frequency peaks
            highs = torchaudio.functional.highpass_biquad(waveform, sample_rate, 5000)
            waveform = waveform + (highs * 0.3) 
            
        elif name == "bass":
            print("[*] Tightening Sub-Bass...")
            # Boost bass (+3dB)
            waveform = waveform * 1.41
            # Ensure mono sub
            mid = torch.mean(waveform, dim=0, keepdim=True)
            waveform = mid.repeat(2, 1) 
            
        elif name == "other":
            print("[*] Widening Synths & Atmos...")
            # Synths stay at 0dB or slight cut to leave room
            waveform = waveform * 0.9
            # Slight stereo widening
            side = waveform[0] - waveform[1]
            waveform[0] = waveform[0] + (side * 0.2)
            waveform[1] = waveform[1] - (side * 0.2)

        processed_stems[name] = waveform

    # --- FINAL MIXDOWN & MASTERING ---
    print("[*] Phase 3: Final AI Master (Soft Clipping & Glue)...")
    
    # Summing with priority
    final_mix = processed_stems["drums"] + processed_stems["bass"] + processed_stems["other"]
    if "vocals" in processed_stems:
        final_mix += processed_stems["vocals"]

    # Soft Clipping (The 'Noisia' Sound)
    # Instead of hard normalization, we use a tanh curve to simulate analog saturation
    # This allows the drums to hit hard while 'gluing' the mix
    final_mix = torch.tanh(final_mix * 1.2) # Drive it a bit into the clipper
    
    # Final peak normalization to -0.1dB
    final_mix = final_mix / (torch.max(torch.abs(final_mix)) + 1e-6)
    final_mix = final_mix * 0.99

    final_path = os.path.join(output_dir, f"{filename}_V3_NOISIA_MASTER.wav")
    torchaudio.save(final_path, final_mix, sample_rate)
    
    print(f"[+] Re-Mastering Complete! File saved to: {final_path}")

if __name__ == "__main__":
    out_dir = "/Users/true/Documents/mix/restored"
    fname = "Noisia - Narcism Mix"
    remaster_mix(out_dir, fname)
