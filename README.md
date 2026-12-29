# Colab GPU Coding Starter

Template untuk menjalankan kod GPU (PyTorch + **Blender Cycles**) menggunakan **GitHub + Google Colab**.

## Projek Tersedia

### 1. Blender Car Drone Top Shot (5s, 30° Evening Sun)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Firdausabu/colab-gpu-starter/blob/main/notebooks/blender_car_drone.ipynb)

- Scene 3D *procedural* kereta memandu di atas jalan raya dengan lampu jalan, *guardrail*, dan pokok tepi jalan.
- Kamera *top-down drone shot* mengekori kereta secara halus selama **5 saat (24 fps = 120 frame)**.
- Pencahayaan petang (**evening golden hour**) dengan matahari pada sudut elevasi **30°**.
- Fail skrip: `src/render_blender.py` | Notebook: `notebooks/blender_car_drone.ipynb`.

### 2. PyTorch CUDA Starter / Benchmark
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Firdausabu/colab-gpu-starter/blob/main/notebooks/gpu_starter.ipynb)

- Ujian GPU (`nvidia-smi`), info VRAM, dan benchmark CPU vs GPU melalui `src/main.py`.

## Cara Guna di Colab

1. Klik butang **Open In Colab** di atas.
2. Pilih **Runtime > Change runtime type > Hardware accelerator > T4 GPU**.
3. Jalankan sel satu per satu (atau **Runtime > Run all**).
4. Selepas ubah kod di GitHub, jalankan semula sel `git pull` di Colab untuk mendapatkan versi terkini.

## Struktur Projek

```text
.
├── notebooks/
│   ├── blender_car_drone.ipynb   # Notebook render video Blender GPU -> MP4
│   └── gpu_starter.ipynb         # Notebook ujian GPU PyTorch
├── src/
│   ├── render_blender.py         # Skrip Blender 4.2 (Cycles GPU)
│   └── main.py                   # Skrip semakan GPU & benchmark PyTorch
├── requirements.txt
├── .gitignore
└── README.md
```
