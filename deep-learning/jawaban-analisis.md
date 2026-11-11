# Jawaban Analisis Modul 08

1. **Berapa parameter masing-masing model jika hidden size disamakan pada 96? Mengapa ini tidak adil?**  
Pada hidden size 96, hitungan encoder + head adalah RNN 19,396 encoder+head dan 1,212,096 total, GRU 57,412 encoder+head dan 1,250,112 total, LSTM 76,420 encoder+head dan 1,269,120 total. Embedding bersama berisi 1,192,700 parameter dan total parameter model diperoleh dengan menambahkannya. Perbandingan hidden yang sama tidak adil untuk menyimpulkan efisiensi sel karena RNN, GRU, dan LSTM masing-masing memiliki 1, 3, dan 4 blok gerbang; kapasitas dan jumlah bobotnya jadi jauh berbeda.

2. **Setelah anggaran disetarakan, model mana yang memiliki rerata akurasi tertinggi? Apakah selisihnya melebihi variasi antar-seed?**  
Rerata validation accuracy tiga seed adalah GRU 0.7842 +/- 0.0106; LSTM 0.7629 +/- 0.0083; RNN 0.5693 +/- 0.0329. Peringkat tertinggi adalah GRU, diikuti LSTM dengan selisih 0.0213; Gap 0.0213 melebihi SD terbesar keduanya (0.0106). Karena simpangan baku dihitung ddof=0 dari tiga seed pada split tetap, hasil ini menunjukkan kestabilan antarinisialisasi dalam protokol yang sama, bukan estimasi variasi antar-split atau hasil test.

3. **Model mana yang tercepat? Apakah urutannya sesuai jumlah gerbang dan parameter?**  
Model tercepat menurut rerata adalah RNN (135.24 s/epoch). Rincian pengukuran: GRU 167.84 +/- 12.32 s/epoch, 3 gerbang, 76,332 encoder+head; LSTM 182.60 +/- 3.45 s/epoch, 4 gerbang, 76,420 encoder+head; RNN 135.24 +/- 2.18 s/epoch, 1 gerbang, 76,156 encoder+head. Jumlah gerbang dan parameter memberi ekspektasi biaya, tetapi tidak menentukan waktu secara persis: hidden size, implementasi kernel PyTorch, panjang urutan, overhead packing, dan noise CPU juga berpengaruh. Karena itu urutan aktual harus dibaca dari pengukuran, bukan disimpulkan dari jumlah gerbang saja.

4. **Apa hubungan kurva f^T dengan forget gate, dan mengapa LSTM masih dapat mengalami vanishing gradient?**  
Pada eksperimen retensi, jika forget gate konstan f=0,9 dan kontribusi input diabaikan, fraksi cell state lama setelah T langkah adalah f^T: 0,9^20 = 0,1216 (12,16%) dan 0,9^100 = 0,0000266 (0,00266%). Jalur gradien melalui cell state juga mengandung produk forget gate sepanjang waktu; nilai di bawah satu yang berulang membuatnya mengecil eksponensial. LSTM dapat mengurangi vanishing gradient, tetapi tidak menghapusnya jika forget gate jauh dari satu, urutannya panjang, atau jalur lain melalui gate/tanh ikut menyusut.

5. **Pilih model untuk perangkat terbatas menggunakan minimal tiga angka dari hasil sendiri.**  
Untuk perangkat terbatas saya memilih GRU: rerata validation accuracy 0.7842 (SD 0.0106), waktu 167.84 s/epoch, dan ukuran model fp32 4.84 MiB (1,269,032 parameter). Aturan keputusan yang dipakai adalah memilih yang tercepat di antara model yang rerata akurasinya tidak lebih dari satu SD di bawah yang tertinggi (0.7737); jadi penghematan waktu tidak dibayar dengan penurunan akurasi yang besar pada eksperimen ini. Ukuran embedding tetap dominan dan test set tidak digunakan untuk memilih.
