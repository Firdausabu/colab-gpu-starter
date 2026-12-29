# Colab GPU Coding Starter

Template untuk menjalankan kod grafik 3D & GPU (**Three.js + FFmpeg**, **Blender Cycles**, dan **PyTorch**) menggunakan **GitHub + Google Colab**.

## Projek Tersedia

### 1. Three.js + FFmpeg — Perodua Myvi 45° Drone Shot (5s, 30° Evening Sun)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Firdausabu/colab-gpu-starter/blob/main/notebooks/threejs_myvi_drone.ipynb)

- Scene 3D **Perodua Myvi** (hatchback kuning metalik, *spoiler*, plat `"MYVI"`, lampu depan & belakang).
- Kamera *drone* pada sudut **45° dari atas** + pencahayaan petang matahari **30°**.
- Dirender *frame-by-frame* di Google Colab menggunakan **Playwright (Headless Chromium) + FFmpeg** → `.mp4`.
- Fail: `threejs/index.html`, `src/render_threejs.py`, `notebooks/threejs_myvi_drone.ipynb`.

### 2. Blender Cycles GPU — Car Drone Top Shot (5s, 30° Evening Sun)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Firdausabu/colab-gpu-starter/blob/main/notebooks/blender_car_drone.ipynb)

- Scene 3D *procedural* kereta memandu di atas jalan raya dengan lampu jalan, *guardrail*, dan pokok tepi jalan.
- Kamera *top-down drone shot* selama **5 saat (24 fps = 120 frame)** menggunakan CUDA + OpenImageDenoise.
- Fail: `src/render_blender.py`, `notebooks/blender_car_drone.ipynb`.

### 3. PyTorch CUDA Starter / Benchmark
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Firdausabu/colab-gpu-starter/blob/main/notebooks/gpu_starter.ipynb)

- Ujian GPU (`nvidia-smi`), info VRAM, dan benchmark CPU vs GPU melalui `src/main.py`.

## Struktur Projek

```text
.
├── notebooks/
│   ├── threejs_myvi_drone.ipynb  # Notebook Three.js + Playwright + FFmpeg -> MP4
│   ├── blender_car_drone.ipynb   # Notebook render video Blender GPU -> MP4
│   └── gpu_starter.ipynb         # Notebook ujian GPU PyTorch
├── threejs/
│   └── index.html                # Scene 3D Three.js Perodua Myvi (45° drone)
├── src/
│   ├── render_threejs.py         # Renderer headless Playwright + FFmpeg
│   ├── render_blender.py         # Skrip Blender 4.2 (Cycles GPU)
│   └── main.py                   # Skrip semakan GPU & benchmark PyTorch
├── requirements.txt
├── .gitignore
└── README.md
```
