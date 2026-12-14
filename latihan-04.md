# Latihan 4: Dropout 0.2 vs 0.5 pada konfigurasi baseline

Pada baseline, model tanpa regularisasi menunjukkan gejala overfitting: train loss turun terus, tetapi validation loss mulai naik setelah epoch tertentu. Pada modul ini, kita akan membandingkan efek dropout dengan dua nilai yang berbeda: 0.2 dan 0.5.

## 1) Prediksi sebelum menjalankan

Untuk konfigurasi baseline yang sama, saya memprediksi:

- Dropout 0.2
  - Train loss: sedikit naik dibanding baseline, karena beberapa neuron dinonaktifkan selama pelatihan dan sinyal yang dipelajari menjadi lebih terbatas.
  - Validation loss: kemungkinan turun sedikit dibanding baseline, karena model menjadi lebih kebal terhadap overfitting.
  - Gap: turun, karena perbedaan antara train loss dan validation loss mengecil.

- Dropout 0.5
  - Train loss: naik lebih jelas dibanding baseline dan dropout 0.2, karena model dipaksa belajar dengan banyak unit yang mati setiap iterasi.
  - Validation loss: bisa turun pada tahap awal jika regularisasi masih bermanfaat, tetapi rentan naik kembali jika terlalu kuat, karena kapasitas representasi berkurang terlalu jauh.
  - Gap: pada umumnya mengecil jika dropout masih moderat, tetapi dapat membesar lagi jika model menjadi underfit dan tidak mampu mempelajari pola yang cukup.

Secara sederhana, prediksi saya adalah:

- dropout 0.2 akan membantu menjaga generalisasi dengan perubahan yang relatif halus;
- dropout 0.5 kemungkinan masih bermanfaat pada kondisi tertentu, tetapi jika terlalu besar dapat menghambat pembelajaran dan membuat kedua angka — train loss dan validation loss — menjadi lebih buruk.

## 2) Bandingkan dengan baseline

Baseline tanpa regularisasi pada notebook memiliki:

- train loss = 0.2103
- validation loss = 0.4594
- gap = 0.2491

Untuk dropout 0.5, notebook menunjukkan hasil berikut:

- train loss = 0.2225
- validation loss = 0.4537
- gap = 0.2312

Dari angka ini, terlihat bahwa dropout 0.5 memang membantu menurunkan validation loss dan gap dibanding baseline, namun efeknya tidak gratis: train loss naik karena model belajar dengan representasi yang lebih lemah dan lebih tidak stabil. Artinya, regularisasi berhasil mengurangi overfitting, tetapi dengan biaya yang harus dibayar pada kemampuan fitting data latih.

## 3) Mengapa dropout yang terlalu besar dapat memperburuk kedua angka sekaligus?

Dropout berfungsi seperti regularisasi: ia secara acak menonaktifkan sebagian neuron selama training. Jika dropout terlalu besar, maka:

1. Model kehilangan banyak informasi selama proses belajar.
   - Unit penting sering dimatikan, sehingga jaringan tidak memiliki cukup kapasitas untuk menangkap pola yang relevan.
   - Akibatnya, model belajar lebih lambat dan sering kali tidak mencapai optimum yang baik.

2. Optimisasi menjadi lebih sulit.
   - Setiap batch membawa variasi yang sangat besar karena neuron yang aktif berubah-ubah.
   - Gradient yang diterima menjadi lebih noisy dan kurang konsisten, sehingga optimizer kesulitan menyatukan parameter menuju solusi yang kuat.

3. Representasi yang dipelajari menjadi terlalu lemah.
   - Model tidak cukup belajar fitur-fitur penting.
   - Karena itu, train loss bisa naik karena model tidak mampu meminimalkan error pada data latih.

4. Validation loss juga bisa naik karena model underfit.
   - Ketika model tidak belajar cukup baik, performa pada data validasi pun menurun.
   - Dengan kata lain, terlalu banyak dropout dapat menghilangkan kapasitas model, bukan hanya mengurangi overfitting.

Jadi, dropout yang terlalu besar bukan hanya membuat gap kecil, tetapi juga dapat membuat model terlalu “dikekang” hingga kehilangan kemampuan untuk belajar. Dalam praktiknya, dropout yang terlalu tinggi cenderung merugikan dua hal sekaligus:

- train loss memburuk karena model underfit;
- validation loss memburuk karena model tidak cukup kuat untuk menangkap pola umum.

Kesimpulan pentingnya adalah: dropout harus dipilih dalam rentang yang moderat. Nilai kecil seperti 0.2 sering kali menyeimbangkan regularisasi dan kapasitas belajar dengan lebih baik, sedangkan nilai besar seperti 0.5 bisa efektif pada beberapa kasus, tetapi berisiko menghambat pembelajaran jika model sudah relatif kecil atau data terlalu sederhana.
