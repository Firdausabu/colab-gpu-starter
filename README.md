# Colab GPU Coding Starter

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Firdausabu/colab-gpu-starter/blob/main/notebooks/gpu_starter.ipynb)

Template asas untuk membangunkan dan menjalankan kod GPU (PyTorch + CUDA) menggunakan **GitHub + Google Colab**.

## Cara Guna

1. Klik butang **Open In Colab** di atas (atau buka terus pautan notebook di Google Colab).
2. Di Google Colab, pergi ke **Runtime > Change runtime type > Hardware accelerator > T4 GPU** (atau GPU lain).
3. Jalankan semua sel (**Runtime > Run all**) — ia akan:
   - menyemak GPU (`nvidia-smi`),
   - *clone* / *pull* repo GitHub ini,
   - memasang pakej dari `requirements.txt`,
   - menjalankan benchmark CPU vs GPU melalui `src/main.py`.

## Struktur Projek

```text
.
├── notebooks/
│   └── gpu_starter.ipynb   # Notebook Google Colab (ready-to-run)
├── src/
│   └── main.py             # Skrip semakan GPU & benchmark PyTorch
├── requirements.txt        # Senarai dependencies Python
├── .gitignore
└── README.md
```

## Aliran Kerja (Workflow)

- Tulis atau kemas kini kod di `src/` dan *push* ke GitHub.
- Di Google Colab, jalankan semula sel **Step 2** (`git pull`) dan **Step 4** (`!python src/main.py`) untuk mendapatkan versi terkini.
