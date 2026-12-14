# Jawaban Analisis Modul 09

1. **Selisih akurasi Transformer penuh terhadap LSTM dan variasi seed**

Akurasi validasi rata-rata Transformer penuh 0.7927 dan LSTM 0.7638, sehingga selisih penuh dikurangi LSTM +0.0289. SD antar-seed masing-masing 0.0041 dan 0.0081; selisih 0.0289 lebih besar dari SD terbesar 0.0081. Ini deskriptif untuk tiga seed pada split tetap, bukan uji signifikansi atau estimasi variasi antar-split.

2. **Dampak penyandian posisi dan probe permutasi**

Akurasi Transformer penuh 0.7927; tanpa penyandian posisi 0.7971, yaitu lebih tinggi +0.0044, bukan menurun pada tiga seed ini. Jadi protokol empat epoch ini tidak menunjukkan peningkatan akurasi dari PE, dan gap itu harus dibaca terhadap SD seed 0.0041 dan 0.0049. Probe permutasi tetap memperlihatkan perubahan logit maksimum 2.24e-08 tanpa PE versus 0.0154 dengan PE: secara struktural, PE membuat model peka terhadap urutan walau manfaat akurasinya belum terukur di hasil ini.

3. **Dampak mask dan probe padding**

Ablasi tanpa mask memiliki akurasi rata-rata 0.7856 dibanding Transformer penuh 0.7927, atau akurasi tanpa mask lebih rendah 0.0071. Probe penambahan padding memberi perubahan logit 0.1453 tanpa mask versus 5.96e-08 dengan mask; massa attention ke kolom padding masing-masing 12.8476 dan 0.00e+00. Tidak muncul galat karena padding adalah token valid secara bentuk dan operasi tensor, tetapi nilainya ikut dihitung sebagai key serta dalam pooling rata-rata.

4. **Waktu LSTM dan Transformer pada panjang 60 dan 120**

Pada n=60, LSTM memerlukan 2.990 ms dan Transformer 4.016 ms per forward batch 64. Pada n=120 nilainya 5.317 ms dan 15.526 ms. LSTM memproses urutan berulang dengan biaya kira-kira O(n), sedangkan attention membentuk interaksi pasangan token O(n**2); rasio waktu n=120 terhadap n=30 pada tabel biaya adalah 3.54x (LSTM) dan 10.35x (Transformer). Angka waktu adalah median lokal, dipengaruhi kernel dan ukuran batch.

5. **Pilihan untuk teks panjang dengan batas memori**

Untuk teks jauh lebih panjang dengan batas memori tetap, saya memilih LSTM sebagai pilihan awal karena memori aktivasi attention tumbuh kuadratik terhadap panjang urutan, meski akurasi validasinya 0.7638 dibanding Transformer penuh 0.7927. Ukuran model fp32 LSTM 4.84 MiB (1,269,120 parameter) dan Transformer 4.84 MiB (1,269,179 parameter); pada n=120 forward terukur masing-masing 5.317 dan 15.526 ms. Pilihan akhir perlu menguji batas panjang serta memori pada perangkat sasaran; test set tidak digunakan untuk tuning.
