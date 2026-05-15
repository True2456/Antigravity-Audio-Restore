# Antigravity Audio Restore 🎧

### AI-Powered Neural Restoration for the Low-Bitrate Era

**Antigravity Audio Restore** is a deep-learning suite designed to bring "lost" audio back to life. Built specifically to handle the "spectral clipping" and artifacts of the early 2000s low-bitrate era (96kbps-128kbps), it uses a hybrid transformer architecture to re-synthesize audio data that was physically discarded during compression.

This isn't just an equalizer or a de-noiser—it's a neural reconstruction engine.

---

## 🚀 Key Features

*   **Neural Source Separation (HTDemucs):** Splitting mixes into high-fidelity stems (Drums, Bass, Vocals, Other) using state-of-the-art transformer models.
*   **Spectral Reconstruction:** Hallucinating missing high-frequency harmonics (12kHz - 48kHz) lost in MP3 compression.
*   **Genre-Intelligent Mastering:** Targeted presets (DnB, Techno, Pop) that automatically adjust energy ratios and transient punch.
*   **Neural De-Spiking:** Sample-level artifact suppression for digital pops and inter-sample clips.
*   **Smart LUFS Normalization:** Adaptive gain staging to ensure consistent loudness across entire DJ mixes.

---

## 🛠 Tech Stack

*   **Core:** Python 3.12, PyTorch, Torchaudio
*   **AI Models:** Facebook/Meta's **Demucs V4** (Hybrid Transformer)
*   **Acceleration:** Apple Metal Performance Shaders (MPS) for M-series Silicon
*   **UI:** CustomTkinter (Modern macOS Glassmorphism aesthetic)

---

## 🏗 Data Flow Model

```mermaid
graph TD
    A[Input Audio: MP3/WAV/FLAC] --> B{Neural Separation Phase}
    B -->|Phase 1| C[Stem: Drums]
    B -->|Phase 1| D[Stem: Bass]
    B -->|Phase 1| E[Stem: Other]
    B -->|Phase 1| F[Stem: Vocals]
    
    C -->|Phase 2| G[Spectral Reconstruction & De-Spiking]
    D -->|Phase 2| H[Sub-Mono Centering & Harmonic Gain]
    E -->|Phase 2| I[Stereo Widening & Resynthesis]
    F -->|Phase 2| J[Vocal Level Balancing]
    
    G & H & I & J --> K{Smart Master V6}
    
    K -->|Phase 3| L[Genre-Aware Gain Staging]
    L -->|Phase 3| M[Soft Clipping & Glue Compression]
    M -->|Phase 3| N[LUFS Normalization]
    
    N --> O[High-Fidelity 48kHz WAV Output]
```

---

## 📖 Installation & Usage

1.  **Launch the .app or DMG:** Open the application.
2.  **Select File:** Drag and drop your low-fidelity mix.
3.  **Choose Preset:** Select 'DnB/Bass' for maximum punch or 'Pop' for vocal clarity.
4.  **Restore:** Let the Neural Engine rebuild the spectral data.

---

## 🎙 A Note on Fidelity

This tool was born out of a desire to hear old, rare promotional mixes (like the legendary Noisia Narcism Mix) as they were meant to be heard—with the weight and "air" that 96kbps compression destroyed. It's meant for the collectors, the sound archaeologists, and the audiophiles.

*Built with passion for sound.*
