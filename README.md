# Sistem Agen Cerdas Terpadu: Kapal Pembersih Sampah Laut

Tugas Besar Praktikum Kecerdasan Buatan — Program Studi Teknik Komputer, Telkom University Surabaya.

Program ini menggabungkan tiga modul praktikum dalam satu sistem simulasi:
1. A* Search (heuristik jarak Manhattan)
2. Breadth-First Search (BFS)
3. Logika Fuzzy Mamdani (2 input, 1 output, 9 aturan)

## Identitas
- Nama: Muhammad Zaki Baridwan
- NIM: 101102400012
- Kelas: ce - 07 - 01

## Daftar File
- config.json : Menyimpan ukuran dan isi peta grid 15x15, titik awal, 5 zona tujuan, serta nilai kepadatan sampah dan tinggi gelombang.
- main.py : Kode utama yang berisi BFS, A*, logika fuzzy Mamdani, visualisasi peta dan grafik dengan Matplotlib, serta menu pengujian.
- grafik_fuzzy.png : Gambar grafik fungsi keanggotaan fuzzy yang otomatis terbuat saat menjalankan menu 4.

## Library yang Dibutuhkan
- Python 3 (dijalankan di Python 3.14.6)
- numpy
- matplotlib

Cara install:
py -m pip install numpy matplotlib

## Cara Menjalankan
1. Buka terminal di dalam folder proyek.
2. Jalankan:
   py main.py
3. Pilihan menu:
   - 1 : Simulasi rute pembersihan pakai A*
   - 2 : Simulasi rute pembersihan pakai BFS
   - 3 : Ubah nilai sampah atau gelombang di salah satu zona (untuk uji perubahan urutan fuzzy)
   - 4 : Jalankan pengujian otomatis (tabel perbandingan A* vs BFS, uji 5 input fuzzy, dan simpan grafik_fuzzy.png)
   - 5 : Keluar

## Ubah Peta & Parameter
Kalau mau mengubah posisi rintangan (-1), bobot perairan (1 tenang, 3 arus sedang, 5 ombak tinggi), titik awal, atau zona tujuan, cukup edit file config.json tanpa menyentuh main.py.