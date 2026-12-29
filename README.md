# Colab GPU Coding Starter

Template untuk menjalankan kod grafik 3D & GPU (**Blender Cycles**, **Three.js + FFmpeg**, dan **PyTorch**) menggunakan **GitHub + Google Colab**.

## Projek Tersedia

### 1. Blender Cycles GPU — Fighter Jet vs Warship (10s, 1080p, 24fps, 240 Frames)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Firdausabu/colab-gpu-starter/blob/main/notebooks/blender_jet_warship.ipynb)

- **3-Shot Cinematic Edit:**
  - `1–72` (0.0–3.0s): **35mm Low Chase Tracking Shot** — wingtip chase, twin afterburners, coastal mist, warship dead ahead.
  - `73–144` (3.0–6.0s): **50mm Weapon Release & Dive Follow** — whip-pan, shallow DOF, 20mm tracers & 2 unguided bombs dropping.
  - `145–240` (6.0–10.0s): **24mm Wide Hero Impact Shot** — ocean crest level, hull ricochet sparks, Blackbody 1200K–4500K fireball, oil smoke, steam & seawater splash plumes.
- **PBR & Atmosphere:** Low-vis jet gray, scorched iridescent titanium nozzles, gold-tinted canopy, weathered/rusted wet warship steel, refractive Ocean Modifier (`res 24`, `200m`, foam layer), Nishita physical sky (`5°` evening sun), bounded coastal mist volumetrics, AgX Medium High Contrast, motion blur (`0.5`), OpenImageDenoise & Fog Glow glare.
- Menyokong `--fx-mode procedural` (pantas & stabil di Colab T4) dan `--fx-mode mantaflow` (OpenVDB Gas 192–256 + Liquid Splash bake).
- Fail: `src/render_jet_warship.py`, `notebooks/blender_jet_warship.ipynb`.

### 2. Three.js + FFmpeg — Perodua Myvi 45° Drone Shot (5s, 30° Evening Sun)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Firdausabu/colab-gpu-starter/blob/main/notebooks/threejs_myvi_drone.ipynb)

- Scene 3D **Perodua Myvi** (hatchback kuning metalik, *spoiler*, plat `"MYVI"`, lampu depan & belakang).
- Kamera *drone* pada sudut **45° dari atas** + pencahayaan petang matahari **30°**.
- Fail: `threejs/index.html`, `src/render_threejs.py`, `notebooks/threejs_myvi_drone.ipynb`.

### 3. Blender Cycles GPU — Car Drone Top Shot (5s, 30° Evening Sun)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Firdausabu/colab-gpu-starter/blob/main/notebooks/blender_car_drone.ipynb)

- Scene 3D *procedural* kereta memandu di atas jalan raya dengan lampu jalan, *guardrail*, dan pokok tepi jalan.
- Fail: `src/render_blender.py`, `notebooks/blender_car_drone.ipynb`.

### 4. PyTorch CUDA Starter / Benchmark
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Firdausabu/colab-gpu-starter/blob/main/notebooks/gpu_starter.ipynb)

- Ujian GPU (`nvidia-smi`), info VRAM, dan benchmark CPU vs GPU melalui `src/main.py`.

## Struktur Projek

```text
.
├── notebooks/
│   ├── blender_jet_warship.ipynb  # Notebook 10s 1080p Fighter Jet vs Warship (Cycles GPU)
│   ├── threejs_myvi_drone.ipynb   # Notebook Three.js + Playwright + FFmpeg -> MP4
│   ├── blender_car_drone.ipynb    # Notebook render video Blender kereta GPU -> MP4
│   └── gpu_starter.ipynb          # Notebook ujian GPU PyTorch
├── threejs/
│   └── index.html                 # Scene 3D Three.js Perodua Myvi (45° drone)
├── src/
│   ├── render_jet_warship.py      # Skrip Blender 4.2 Fighter Jet vs Warship (Cycles GPU)
│   ├── render_threejs.py          # Renderer headless Playwright + FFmpeg
│   ├── render_blender.py          # Skrip Blender 4.2 kereta drone
│   └── main.py                    # Skrip semakan GPU & benchmark PyTorch
├── requirements.txt
├── .gitignore
└── README.md
```
