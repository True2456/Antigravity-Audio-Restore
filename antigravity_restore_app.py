import os
import sys
import torch
import torchaudio
import threading
import subprocess
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image

# --- BACKEND ENGINE ---
class RestorationEngine:
    def __init__(self, log_callback, progress_callback):
        self.log = log_callback
        self.progress = progress_callback
        self.sample_rate = 48000

    def run_restoration(self, input_path, output_dir, genre):
        try:
            self.log(f"[*] Starting Neural Restoration for: {os.path.basename(input_path)}")
            self.progress(0.1)

            # 1. Neural Source Separation
            self.log("[*] Phase 1: Neural Source Separation (using HTDemucs)...")
            cmd = [
                "/opt/homebrew/bin/python3.12", "-m", "demucs.separate",
                "-n", "htdemucs", "--device", "mps",
                "--out", output_dir, input_path
            ]
            subprocess.run(cmd, check=True)
            self.progress(0.6)

            # 2. Loading Stems & De-Spiking
            filename = os.path.splitext(os.path.basename(input_path))[0]
            stems_dir = os.path.join(output_dir, "htdemucs", filename)
            stems = ["drums.wav", "bass.wav", "other.wav", "vocals.wav"]
            waveforms = {}

            self.log("[*] Phase 2: Spectral Reconstruction & De-Spiking...")
            for stem in stems:
                path = os.path.join(stems_dir, stem)
                if not os.path.exists(path): continue
                
                wf, sr = torchaudio.load(path)
                if sr != self.sample_rate:
                    wf = torchaudio.transforms.Resample(sr, self.sample_rate)(wf)
                
                # De-Spike logic
                diff = torch.abs(wf[:, 1:] - wf[:, :-1])
                wf[:, 1:][diff > 0.5] = (wf[:, :-1][diff > 0.5] + wf[:, 1:][diff > 0.5]) / 2.0
                waveforms[stem.replace(".wav", "")] = wf

            # 3. Smart Mastering & Genre Adaptation
            self.log(f"[*] Phase 3: Smart Mastering (Preset: {genre})...")
            presets = {
                "DnB/Bass": {"drums": 1.78, "bass": 1.41, "other": 0.9, "vocals": 0.8, "drive": 1.35},
                "Techno/House": {"drums": 1.41, "bass": 1.26, "other": 1.0, "vocals": 0.9, "drive": 1.25},
                "Pop": {"drums": 1.12, "bass": 1.12, "other": 1.12, "vocals": 1.26, "drive": 1.15},
                "Ambient": {"drums": 0.8, "bass": 1.12, "other": 1.41, "vocals": 1.0, "drive": 1.1}
            }
            p = presets.get(genre, presets["DnB/Bass"])

            # Combine Stems
            final_mix = waveforms["drums"] * p["drums"] + \
                        waveforms["bass"] * p["bass"] + \
                        waveforms["other"] * p["other"]
            if "vocals" in waveforms:
                final_mix += waveforms["vocals"] * p["vocals"]

            # Soft Clip & Final Normalization
            final_mix = torch.tanh(final_mix * p["drive"])
            final_mix = final_mix / (torch.max(torch.abs(final_mix)) + 1e-6)
            
            out_path = os.path.join(output_dir, f"{filename}_AI_RESTORED_{genre.replace('/', '_')}.wav")
            torchaudio.save(out_path, final_mix, self.sample_rate)

            self.progress(1.0)
            self.log(f"[+] Success! Restored file: {out_path}")
            return out_path

        except Exception as e:
            self.log(f"[!] Error: {str(e)}")
            return None

# --- FRONTEND APP ---
class AntigravityApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Antigravity AI Audio Restore")
        self.geometry("700x550")
        ctk.set_appearance_mode("dark")
        
        # UI Elements
        self.grid_columnconfigure(0, weight=1)
        
        # Header
        self.label = ctk.CTkLabel(self, text="SONIFY AI | AUDIO RESTORATION", font=("Inter", 24, "bold"), text_color="#A855F7")
        self.label.grid(row=0, column=0, padx=20, pady=30)

        # File Selection
        self.file_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.file_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        
        self.entry = ctk.CTkEntry(self.file_frame, placeholder_text="Select Audio File...", width=400)
        self.entry.pack(side="left", padx=10)
        
        self.browse_btn = ctk.CTkButton(self.file_frame, text="Browse", command=self.browse_file, width=100)
        self.browse_btn.pack(side="left")

        # Genre Selection
        self.genre_label = ctk.CTkLabel(self, text="Select Genre Preset:")
        self.genre_label.grid(row=2, column=0, padx=20, pady=(20, 5))
        
        self.genre_menu = ctk.CTkOptionMenu(self, values=["DnB/Bass", "Techno/House", "Pop", "Ambient"])
        self.genre_menu.grid(row=3, column=0, padx=20, pady=5)

        # Progress Ring (represented as a bar here for stability)
        self.progress_bar = ctk.CTkProgressBar(self, width=500, height=15, progress_color="#A855F7")
        self.progress_bar.grid(row=4, column=0, padx=20, pady=30)
        self.progress_bar.set(0)

        # Restore Button
        self.restore_btn = ctk.CTkButton(self, text="RESTORE & MASTER", font=("Inter", 16, "bold"), 
                                         fg_color="#A855F7", hover_color="#7E22CE", height=50, command=self.start_restoration)
        self.restore_btn.grid(row=5, column=0, padx=20, pady=10)

        # Console Log
        self.console = ctk.CTkTextbox(self, height=120, width=600, font=("Courier", 12))
        self.console.grid(row=6, column=0, padx=20, pady=20)
        self.log("Ready to process.")

    def log(self, msg):
        self.console.insert("end", msg + "\n")
        self.console.see("end")

    def browse_file(self):
        file = filedialog.askopenfilename(filetypes=[("Audio Files", "*.mp3 *.wav *.flac *.aiff")])
        if file:
            self.entry.delete(0, "end")
            self.entry.insert(0, file)

    def update_progress(self, val):
        self.progress_bar.set(val)

    def start_restoration(self):
        path = self.entry.get()
        genre = self.genre_menu.get()
        if not path or not os.path.exists(path):
            self.log("[!] Please select a valid audio file.")
            return

        self.restore_btn.configure(state="disabled")
        self.progress_bar.set(0.05)
        
        engine = RestorationEngine(self.log, self.update_progress)
        out_dir = os.path.dirname(path)
        
        # Run in separate thread
        thread = threading.Thread(target=lambda: self.run_engine(engine, path, out_dir, genre))
        thread.start()

    def run_engine(self, engine, path, out_dir, genre):
        engine.run_restoration(path, out_dir, genre)
        self.restore_btn.configure(state="normal")

if __name__ == "__main__":
    app = AntigravityApp()
    app.mainloop()
