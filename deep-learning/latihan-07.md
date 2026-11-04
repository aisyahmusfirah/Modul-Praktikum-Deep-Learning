# Catatan Latihan Modul 07 - Recurrent Neural Network

| Komponen | Isian |
|---|---|
| Nama | Aisyah Musfirah |
| NIM | 123450084 |
| Kelas | RA |
| Tanggal praktikum | 2026-11-04 |
| Dataset | AG News CSV; split latih-validasi terstratifikasi dari train resmi |
| Seed | 84 |
| Device | CPU |

## 1. Prediksi Sebelum Menjalankan Kode

Prediksi berikut dicatat sebelum menjalankan sel eksperimen pada `M07_123450084.ipynb`. Protokol yang dipakai adalah 12.000 contoh latih, 3.000 validasi, vocabulary dari subset latih dengan `min_freq=2`, panjang maksimum 60, embedding 100, hidden 128, Adam `1e-3`, batch 64, dan 5 epoch.

| Perbandingan | Prediksi | Dasar prediksi |
|---|---|---|
| `h_n` terkemas vs `H[:, -1]` pada teks pendek | Representasinya akan berbeda nyata; selisih maksimum tidak nol. | `H[:, -1]` mengikutkan langkah padding, sedangkan packing menghentikan RNN pada panjang asli. |
| Tambahan 20 token `<pad>` | `h_n` berubah nyaris nol; `H[:, -1]` berubah nyata. | Packing memakai panjang asli; RNN tanpa packing terus memperbarui keadaan pada padding. |
| Vocabulary dan parameter | Vocabulary akan berisi puluhan ribu token; embedding akan menyumbang sebagian besar parameter (diperkirakan >95%). | Embedding memiliki sekitar `vocabulary x 100` bobot, sedangkan RNN dan head berukuran jauh lebih kecil. |
| Akurasi empat model inti | RNN packing diperkirakan mengungguli RNN tanpa packing. Rerata embedding mungkin mendekati RNN packing karena klasifikasi berita banyak terbantu kata kunci. | Model tanpa packing memakai keadaan akhir yang tercemar padding; representasi rerata tetap mempertahankan informasi kata tetapi mengabaikan urutan. |
| Clipping gradien | Akurasi packing dengan dan tanpa clipping kemungkinan berdekatan; clipping diharapkan menahan update yang normanya besar. | Clipping membatasi gradien setelah normanya dicatat, tetapi tidak selalu meningkatkan akurasi pada setiap run. |
| Run panjang/hidden | `MAKS=30` akan lebih cepat dari `MAKS=60`; hidden 64 lebih ringan daripada hidden 128. Akurasi mungkin sedikit turun saat konteks atau kapasitas dikurangi. | Komputasi berulang sepanjang waktu dan ukuran keadaan menentukan biaya; truncation dapat menghilangkan konteks. |
| Akurasi menurut panjang | Teks `<20` token diperkirakan lebih sulit karena konteks lebih sedikit; dugaan ini belum tentu berlaku pada data aktual. | Judul/ringkasan yang lebih pendek berpotensi memberi petunjuk kelas yang lebih sedikit. |
| Validasi vs test | Akurasi test diperkirakan dekat dengan validasi, dengan selisih beberapa poin persentase atau kurang. | Kedua set berasal dari dataset yang sama, tetapi test tidak dipakai memilih model. |

## 2. Hasil Aktual

Dataset menghasilkan vocabulary 17.053 token dan 4,48% token validasi menjadi `<unk>`. Tensor latih berbentuk `(12000, 60)` dengan median panjang 39 token. Bentuk tensor model untuk empat contoh adalah `X=(4, 60)`, `E=(4, 60, 100)`, `H=(4, 60, 128)`, dan `h_n=(1, 4, 128)`.

Tabel embedding berisi 1.705.300 dari total 1.735.256 parameter (98,3%). Panjang deret mengubah komputasi, bukan jumlah parameter.

| Bukti padding | Hasil aktual |
|---|---:|
| Panjang contoh pendek / panjang | 13 / 60 token |
| Selisih maksimum `h_n` dan `H[:, -1]`, contoh pendek | 0.928599 |
| Selisih maksimum `h_n` dan `H[:, -1]`, contoh panjang | 0.000000 |
| Perubahan `h_n` setelah tambah 20 `<pad>` | 0 untuk kedua contoh |
| Perubahan `H[:, -1]` setelah tambah 20 `<pad>` | `3.73e-08` (pendek), `0.92884` (panjang) |

`h_n` stabil karena packing memakai panjang asli. Representasi tanpa packing sudah berbeda jauh pada contoh pendek; penambahan padding selanjutnya hampir tidak mengubah keadaan pendek karena batch awal sudah memuat banyak posisi padding, sedangkan keadaan contoh panjang berubah nyata.

| Run inti | Validation loss | Validation accuracy |
|---|---:|---:|
| Rerata embedding | 0.4160 | 0.8690 |
| RNN tanpa packing | 1.4197 | 0.2583 |
| RNN packing | 0.7544 | 0.7317 |
| RNN packing + clip 1.0 | 0.7103 | 0.7560 |

Hasil ini menunjukkan prediksi bahwa packing mengungguli RNN tanpa packing tepat, tetapi prediksi bahwa RNN packing akan mengungguli pembanding rerata embedding tidak tepat pada protokol lima epoch ini. Rerata embedding mencapai akurasi tertinggi di antara empat run inti.

| Run tambahan | Validation loss | Validation accuracy | Detik/epoch |
|---|---:|---:|---:|
| RNN packing, MAKS=30, clip 1.0, hidden 128 | 0.6994 | 0.7657 | 2.4641 |
| RNN packing, MAKS=60, clip 1.0, hidden 128 | 0.7103 | 0.7560 | 3.8905 |
| RNN packing, MAKS=60, clip 1.0, hidden 64 | 0.6883 | 0.7553 | 3.3744 |
| RNN packing, MAKS=60, clip 1.0, hidden 128 | 0.7103 | 0.7560 | 3.9419 |

Model terbaik dari empat run inti adalah rerata embedding: validation accuracy 0.8690 dan test accuracy 0.8628 (test dievaluasi satu kali). Pada model itu, akurasi validasi per panjang adalah `<20`: 0.7407 (54 contoh), `20-40`: 0.8597 (1.725 contoh), dan `>40`: 0.8878 (1.221 contoh). Kelompok `<20` memiliki tingkat kesalahan tertinggi pada model inti terbaik, tetapi jumlah sampelnya kecil.

## 3. Perbandingan Prediksi dan Hasil

| Aspek | Prediksi | Hasil aktual | Kecocokan dan penjelasan |
|---|---|---|---|
| Pengaruh padding pada `h_n` dan `H[:, -1]` | `h_n` stabil; `H[:, -1]` berubah nyata. | `h_n` berubah 0; `H[:, -1]` berubah `3.73e-08` pada contoh pendek dan 0.92884 pada contoh panjang. | Sesuai pada contoh panjang; perubahan contoh pendek nyaris nol karena padding sebelumnya sudah panjang. Namun representasi pendek tanpa packing tetap berbeda 0.928599 dari `h_n`. |
| Proporsi parameter embedding | >95%. | 98,3% (1.705.300/1.735.256). | Sesuai; vocabulary menentukan besar tabel embedding. |
| Ranking akurasi model inti | Packing lebih baik dari tanpa packing; rerata embedding bisa mendekati. | Rerata embedding 0.8690; packing 0.7317; tanpa packing 0.2583. | Packing jauh mengungguli RNN tanpa packing; pembanding rerata embedding justru tertinggi, sehingga urutan eksplisit tidak otomatis memberi keuntungan pada anggaran lima epoch ini. |
| Dampak clipping | Akurasi kemungkinan mirip; norma pra-clipping dapat tetap bervariasi. | Akurasi packing naik dari 0.7317 menjadi 0.7560; rerata norma pra-clip 2.1586 vs 2.5564. | Clip meningkatkan akurasi 2,43 poin persentase pada run ini; norma yang dicatat adalah sebelum clip, jadi tidak harus lebih kecil pada run clip. |
| Panjang teks dan akurasi | Kelompok <20 token mungkin lebih sulit. | Akurasi `<20` 0.7407, `20-40` 0.8597, `>40` 0.8878. | Sesuai pada validasi ini; kelompok pendek hanya 54 contoh. |
| Validasi dan test | Hasil berdekatan. | 0.8690 vs 0.8628 untuk rerata embedding. | Selisih 0,62 poin persentase; cukup dekat. |

## 4. Eksperimen Panjang Maksimum 30 vs 60

### Prediksi sebelum run MAKS=30/60

Perbandingan memakai arsitektur RNN packing dengan hidden 128, seed 84, optimizer Adam `1e-3`, batch 64, dan lima epoch. Konfigurasi clipping mengikuti run RNN terbaik pada validasi; hanya panjang maksimum yang diubah. Prediksi di bagian ini dicatat sebelum verifikasi ulang terarah atas pasangan run 30/60. Hasil full run sebelumnya hanya menjadi hasil awal, bukan prediksi.

| Metrik | Prediksi untuk MAKS=30 dibanding MAKS=60 |
|---|---|
| Akurasi validasi | Kemungkinan sedikit lebih rendah karena token sesudah posisi ke-30 dibuang. Penurunan dapat kecil bila informasi kelas terutama muncul di awal teks. |
| Waktu per epoch | Lebih singkat, sebab RNN memproses paling banyak separuh langkah waktu untuk contoh yang panjangnya di atas 30. Percepatan tidak harus tepat 2x karena overhead batch, padding, evaluasi, dan panjang asli bervariasi. |
| Golongan yang paling terdampak | `>40` token, karena seluruh contoh pada kelompok itu terpotong setidaknya 11 token; kelompok `20-40` hanya terdampak pada contoh 31-40 token, sedangkan `<20` tidak terpotong. |

### Hasil aktual dan perbandingan

Verifikasi terarah menghasilkan validation accuracy yang sama dengan full run: 0.7657 untuk MAKS=30 dan 0.7560 untuk MAKS=60. Pada metrik notebook, waktu per epoch (training dan validasi) adalah 2.4641 vs 3.8905 detik; MAKS=30 lebih cepat 1.4264 detik (36,7%). Pada verifikasi terarah, waktu training saja adalah 2.2851 vs 3.3626 detik, atau 32,0% lebih cepat. Prediksi waktu lebih singkat cocok; besar penghematan bergantung pada apakah evaluasi validasi ikut dihitung.

| Golongan berdasarkan panjang asli | Jumlah | Akurasi MAKS=30 | Akurasi MAKS=60 | Selisih 30-60 |
|---|---:|---:|---:|---:|
| `<20` | 54 | 0.7222 | 0.6667 | +5,56 poin persentase |
| `20-40` | 1.725 | 0.7629 | 0.7519 | +1,10 poin persentase |
| `>40` | 1.221 | 0.7715 | 0.7658 | +0,57 poin persentase |

Prediksi bahwa akurasi MAKS=30 akan turun tidak cocok dengan hasil. Secara mekanis, kelompok `>40` paling terdampak: seluruh teks 41-60 token dipotong menjadi 30 token. Kelompok `20-40` hanya teks 31-40 yang terpotong, sementara `<20` tidak terpotong. Namun, perubahan akurasi terbesar justru terjadi pada `<20`, yang tidak dipotong; itu efek tidak langsung dari model yang dilatih ulang pada masukan berbeda dan bukan bukti bahwa token pendek terpotong. Pada data ini, kelompok `>40` mengalami pemotongan paling banyak tetapi akurasinya tetap naik tipis 0,57 poin.
