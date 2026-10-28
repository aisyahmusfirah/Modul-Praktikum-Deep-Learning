# Prediksi Sebelum Menjalankan Model - Modul 2

## Prediksi sebelum eksperimen

1. Loss awal akan tinggi.
   - Jaringan XOR jelas tidak linearly separable.
   - Dengan parameter awal acak, model belum bisa membedakan pola `00, 01, 10, 11`, sehingga loss awal diprediksi besar, sekitar di atas 0.6.

2. Kecepatan penurunan loss akan sangat tergantung pada komponen yang benar dalam training loop.
   - Jika `zero_grad()` tidak dipanggil, gradien akan menumpuk dan update parameter menjadi tidak stabil.
   - Tanpa `ReLU`, model akan tetap linear dan tidak bisa mempelajari XOR.
   - Jika urutan `backward()` dan `optimizer.step()` salah, loss tidak akan turun dengan baik.
   - Dengan semua komponen yang benar, loss akan turun cepat setelah beberapa iterasi.

3. Bentuk decision boundary akan berubah menjadi non-linear.
   - XOR membutuhkan batas keputusan yang bukan garis lurus; keputusan yang benar harus memisahkan empat kuadran dengan pola yang kompleks.
   - Dengan `ReLU` hidden layer dan arsitektur `2 -> 4 -> 1`, boundary akan membentuk pola bentukan non-linear yang cocok untuk XOR.

---

## Hasil aktual pada eksperimen

Karena Modul 2 tidak memakai validation split formal, hasil aktual yang dibandingkan adalah metrik eksperimen pada data XOR itu sendiri (loss dan akurasi prediksi), bukan validation set terpisah.

| Versi eksperimen | Loss awal | Loss akhir | Prediksi benar | Catatan |
|---|---:|---:|---:|---|
| Baseline rusak | 0.7204 | 0.7204 | 0/4 | Tidak belajar |
| Perbaikan-2 | 0.7204 | 0.6963 | 2/4 | Masih belum stabil |
| Perbaikan-3 | 0.7204 | 0.6933 | 2/4 | `zero_grad()` ditambahkan, tetapi tetap gagal karena missing non-linearity |
| Perbaikan-4 | 0.7084 | 0.4971 | 3/4 | ReLU ditambahkan, tetapi model belum optimal |
| Final (semua perbaikan) | 0.6931 | 0.0319 | 4/4 | Berhasil |

---

## Perbandingan prediksi vs hasil aktual

| Aspek | Prediksi | Hasil aktual | Status |
|---|---|---|---|
| Loss awal | Tinggi karena parameter acak dan XOR sulit | 0.7204-0.7084 pada berbagai eksperimen awal | Sesuai |
| Kecepatan penurunan loss | Cepat bila semua komponen benar; lambat atau gagal bila ada bug | Loss turun dari 0.6931 menjadi 0.0319 pada eksperimen final; versi rusak tetap stagnan | Sesuai |
| Bentuk decision boundary | Harus non-linear untuk XOR | Model final memisahkan keempat pola XOR dengan benar | Sesuai |
| Pengaruh `zero_grad()` | Sangat penting agar gradien tidak menumpuk | Tanpa `zero_grad()`, loss tetap stagnan atau melenceng | Sesuai |
| Pengaruh ReLU | Wajib untuk menambahkan non-linearity | Tanpa ReLU, hasil masih 2/4 atau 3/4; dengan ReLU + langkah benar, model mencapai 4/4 | Sesuai |

---

## Kesimpulan

Prediksi awal saya tepat: loss awal memang tinggi, penurunan loss sangat bergantung pada urutan backprop dan update parameter, serta bentuk boundary harus non-linear agar XOR dapat dipelajari dengan benar. Hasil aktual membuktikan bahwa `zero_grad()`, urutan `backward()` sebelum `step()`, dan penggunaan `ReLU` adalah komponen penting. Setelah semua perbaikan diterapkan, model final berhasil menurunkan loss hingga 0.0319 dan memprediksi semua empat contoh XOR dengan benar.