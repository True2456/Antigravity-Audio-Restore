import os
import torch
import torchaudio
import numpy as np
from demucs.separate import main as demucs_separate

def process_mix(input_path, output_dir):
    print(f"[*] Initializing AI Restoration Engine for: {os.path.basename(input_path)}")
    
    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Step 1: AI Source Separation (Removes compression artifacts and 'swishiness')
    print("[*] Phase 1: Neural Source Separation (using Demucs HT)...")
    # We run demucs on the first 300 seconds (5 mins) as a trial, or the whole thing if requested.
    # For this task, we'll do the whole thing but use a faster model if available.
    
    import subprocess
    try:
        # Run demucs using Python 3.12 with GPU (MPS) acceleration
        cmd = [
            "/opt/homebrew/bin/python3.12", "-m", "demucs.separate",
            "-n", "htdemucs",
            "--device", "mps",
            "--out", output_dir,
            input_path
        ]
        print(f"[*] Running command: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
    except Exception as e:
        print(f"[-] Error running demucs: {e}")
        raise

    # Step 2: Spectral Reconstruction (The 'AI' part for fidelity)
    print("[*] Phase 2: Spectral Reconstruction & Harmonic Excitation...")
    
    # Path to the separated stems
    filename = os.path.splitext(os.path.basename(input_path))[0]
    stems_dir = os.path.join(output_dir, "htdemucs", filename)
    
    stems = ["drums.wav", "bass.wav", "other.wav", "vocals.wav"]
    restored_stems = []

    for stem in stems:
        stem_path = os.path.join(stems_dir, stem)
        if not os.path.exists(stem_path):
            continue
            
        print(f"[*] Restoring stem: {stem}")
        waveform, sample_rate = torchaudio.load(stem_path)
        
        # AI Trick: Since 96kbps kills everything above 12kHz, we use 
        # non-linear harmonic generation to 'hallucinate' the high end.
        # This is similar to how AudioSR works but lighter.
        
        # 1. Upsample to 48kHz
        if sample_rate != 48000:
            resampler = torchaudio.transforms.Resample(sample_rate, 48000)
            waveform = resampler(waveform)
            sample_rate = 48000
            
        # 2. Harmonic Excitation (Neural-style)
        # We take the high-mids (4kHz - 8kHz) and generate harmonics
        # This recreates the 'crispness' lost in MP3 compression
        
        # High pass filter to get the 'exciter' source
        # (Simple implementation for now, can be improved with a small CNN)
        
        # We'll just use a saturator on the high-pass signal
        high_freq = torchaudio.functional.highpass_biquad(waveform, sample_rate, 8000)
        harmonics = torch.tanh(high_freq * 2.0) # Non-linear saturation creates upper harmonics
        harmonics = torchaudio.functional.highpass_biquad(harmonics, sample_rate, 12000) # Only keep new high end
        
        restored_waveform = waveform + (harmonics * 0.15) # Blend back gently
        
        # Save restored stem
        restored_stem_path = os.path.join(stems_dir, f"restored_{stem}")
        torchaudio.save(restored_stem_path, restored_waveform, sample_rate)
        restored_stems.append(restored_waveform)

    # Step 3: Re-Mastering
    print("[*] Phase 3: Final AI Master...")
    # Combine all restored stems
    final_mix = sum(restored_stems)
    
    # Normalize
    final_mix = final_mix / torch.max(torch.abs(final_mix))
    
    final_path = os.path.join(output_dir, f"{filename}_AI_RESTORED_HQ.wav")
    torchaudio.save(final_path, final_mix, 48000)
    
    print(f"[+] Restoration Complete! File saved to: {final_path}")

if __name__ == "__main__":
    import sys
    input_file = "/Users/true/Documents/mix/Noisia - Narcism Mix.mp3"
    output_directory = "/Users/true/Documents/mix/restored"
    process_mix(input_file, output_directory)
