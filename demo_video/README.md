# Kit rekam video demo (UAS)

Folder ini berisi semua yang dibutuhkan untuk merekam ulang **video demo UAS**
(2:46, 1280x720, 60 fps, dengan narasi dan subtitle) di PC mana pun. Tidak ada
rekam layar manual, tidak ada edit suara, dan tidak ada tombol yang perlu
ditekan. Satu perintah menghasilkan satu file MP4 yang siap dikumpulkan.

| File | Isi |
|---|---|
| `record_demo.py` | Perekam otomatis. Menjalankan `Simulation` + `Renderer` proyek dengan dt tetap 1/60 s, menekan tombol modul tepat saat narasi menyebutnya, menggerakkan kamera per adegan, menambah label adegan, sorotan HUD, subtitle, dan tanda tombol, lalu menyimpan video bersama suaranya. |
| `narration.flac` | Narasi bersih, 9 adegan disambung (152,5 s). Salah ucap sudah dibuang. |
| `timeline.json` | Waktu tiap adegan dan tiap kata narasi, dipakai untuk jadwal tombol dan subtitle. |
| `requirements.txt` | `imageio-ffmpeg` (ffmpeg ikut terpasang, tidak perlu instal apa pun lagi). |

## Langkah merekam (Windows, PowerShell)

```powershell
git clone https://github.com/Azfa025/island-raylib.git
cd island-raylib
git checkout demo-video-kit
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -r demo_video\requirements.txt
.venv\Scripts\python demo_video\record_demo.py
```

Kalau repo sudah ada, cukup `git fetch` lalu `git checkout demo-video-kit`, dan
lanjut dari baris `pip install`.

Yang terjadi:

1. **Sekitar 1 menit tanpa jendela.** Script memilih *warm-up* (berapa detik
   simulasi berjalan sebelum frame pertama) supaya kawanan burung benar-benar
   mendekati kapal saat narasi "interaksi ketiga". Biasanya langsung 34 s.
2. **Sekitar 3-4 menit render** (lebih cepat di PC kencang). Jendela raylib
   terbuka dan menampilkan video yang sedang direkam. **Jangan ditutup atau
   di-minimize**, biarkan sampai menutup sendiri.
3. **Sekitar 1-3 menit kompresi akhir** dan penggabungan suara. Selama
   merekam, encoder sengaja dibuat ringan supaya tidak merebut CPU dari
   simulasi (yang diukur untuk angka FPS di HUD); kompresi beratnya baru
   dikerjakan setelah semua frame terekam.
4. Hasilnya `Video_Demo_Tropical_Beach_Diorama.mp4` di root repo (sekitar
   55-60 MB). Di akhir tercetak blok `SELESAI`.

### Membaca ringkasan `SELESAI`

```
FPS di HUD: rata-rata 60.0, minimum 60; 100% frame <= 16.7 ms (= 60 FPS)
```

FPS di HUD video adalah **pengukuran asli**: waktu kerja tiap frame (simulasi +
gambar) di PC yang merekam. Biaya menyalin frame untuk video tidak dihitung,
dan angkanya dibatasi 60 seperti vsync. Kalau baris di atas di bawah 95%,
tutup aplikasi berat (browser, game, OBS) lalu jalankan ulang perintah
terakhir saja.

### Opsi

| Perintah | Kegunaan |
|---|---|
| `... record_demo.py --preview 20,92.8,152.5` | Simpan beberapa frame PNG (detik video) ke `demo_video/preview/` untuk dicek cepat tanpa render penuh. |
| `... record_demo.py --bench` | Ukur FPS real-time program asli (`Renderer.draw`, persis jalur `main.py`) selama 8 detik. |
| `... record_demo.py --warmup 34` | Lewati pemilihan otomatis dan pakai warm-up tertentu. |
| `... record_demo.py --out D:\video.mp4` | Simpan ke lokasi lain. |

## Isi video (untuk mengecek hasil)

| Waktu | Adegan | Yang terlihat |
|---|---|---|
| 0:00 | Pembuka | Kartu judul, menu bantuan; tombol H menutupnya |
| 0:19 | HUD | Kotak sorot berpindah: FPS/frame ms, lalu tiap modul |
| 0:34 | Modul A | Kamera mengikuti kapal; tombol 2 x3 (laju naik), tombol 1 x3 |
| 0:54 | Modul C | Pohon kelapa; G (hembusan), 3 x2 (pegas lunak), G lagi, 4 x2 |
| 1:19 | Modul D partikel | Api unggun; 5 x2 = emisi x0, **api padam** dan partikel 0; 6 x2 menyalakan lagi |
| 1:37 | Modul D boids | 7 sampai separasi 0 (burung menumpuk), 8 sampai 7,2 (merenggang) |
| 1:57 | Modul F | Asap dari grid fluida 56 x 28 |
| 2:12 | Interaksi | 0 sampai angin +3 m/s: asap, mahkota pohon, dan burung ikut berbalik arah |
| 2:30 | Interaksi ketiga | Kapsul zona hindar di sekitar kapal; burung di dalam zona ditandai merah |
| 2:38 | Penutup | Backspace (reset), kartu "Terima kasih" |

## Catatan untuk Claude di PC yang merekam

- Tugasnya cukup menjalankan langkah di atas. Kode proyek dan file di folder
  ini tidak perlu diubah.
- Video hasil sengaja ada di `.gitignore`. Jangan di-commit; kirim file MP4-nya
  ke pemilik proyek.
- Kalau `pip install` raylib gagal di versi Python yang terpasang, buat ulang
  `.venv` dengan Python 3.13 (versi yang dipakai saat kit ini dibuat).
- Durasi yang benar 166,5 s. Jendela raylib berukuran 1280x720; video selalu
  1280x720 berapa pun resolusi layar dan skala DPI-nya.
