# Laporan Praktikum Modul 2 - Backpropagation dan Automatic Differentiation

## Identitas Praktikan

| Komponen | Isian |
|---|---|
| Nama | Aisyah Musfirah |
| NIM | 123450084 |
| Kelas | RA |
| Modul | M02 - Backpropagation dan Automatic Differentiation |
| Tanggal praktikum | 2026-09-23 |
| Seed/varian individual | 84 |
| Device | CPU |

## Ringkasan Singkat

Praktikum ini mempelajari forward pass, backpropagation manual, automatic differentiation, dan diagnosis training loop pada jaringan saraf. Kasus pertama menggunakan jaringan $2 \rightarrow 2 \rightarrow 1$ dengan ReLU dan BCE-with-logits. Gradien manual cocok dengan PyTorch autograd, sedangkan gradient checking pada sembilan komponen parameter menghasilkan relative error maksimum $1.00 \times 10^{-10}$. Pada kasus XOR, kesalahan training loop diidentifikasi melalui penggunaan loss, urutan backward-update, akumulasi gradien, dan aktivasi hidden layer. Setelah diperbaiki dengan training loop yang benar, loss akhir menjadi $0.0319$ dan keempat prediksi XOR benar.

## 1. Tujuan dan Hipotesis

### 1.1 Tujuan

1. Menghitung gradien jaringan kecil secara manual menggunakan aturan rantai.
2. Memeriksa kesesuaian gradien manual dengan PyTorch autograd dan finite difference.
3. Menemukan serta memperbaiki kesalahan umum pada training loop XOR.

### 1.2 Hipotesis sebelum eksperimen

| Perbandingan | Prediksi | Alasan teknis |
|---|---|---|
| Gradien manual vs autograd | Hasil akan sama hingga toleransi numerik | Keduanya menghitung aturan rantai pada graf komputasi yang sama. |
| Gradient checking dengan finite difference | Error relatif kecil tetapi tidak persis nol | Selisih terpusat dipengaruhi epsilon dan pembulatan floating-point. |
| Training loop dengan ReLU dan urutan update yang benar vs loop rusak | Loop benar akan menurunkan loss dan mempelajari XOR | XOR memerlukan non-linearitas, gradien baru, dan pembaruan parameter yang tepat. |

## 2. Data dan Protokol Eksperimen

### 2.1 Dataset dan split

| Komponen | Nilai |
|---|---|
| Dataset | Kasus numerik buatan notebook dan XOR |
| Jumlah kelas/target | Biner, target $y \in \{0,1\}$ |
| Train/validation/test | Tidak digunakan; seluruh XOR dipakai sebagai satu batch penuh |
| Cara split | Tidak ada split; seed eksperimen 84 |
| Praproses utama | `float64`, sigmoid hanya untuk membaca probabilitas/prediksi |

Tidak ada kebocoran data karena notebook tidak memakai dataset terpisah atau proses tuning berbasis test set.

### 2.2 Konfigurasi yang dikendalikan

| Komponen | Nilai yang digunakan |
|---|---|
| Arsitektur kasus 1 | $2 \rightarrow 2 \rightarrow 1$, ReLU hidden, satu logit output |
| Arsitektur XOR final | $2 \rightarrow 4 \rightarrow 1$, ReLU hidden, satu logit output |
| Loss function | `BCEWithLogitsLoss` |
| Optimizer | SGD |
| Learning rate | $0.1$ |
| Batch size | Satu batch penuh berisi 4 contoh XOR |
| Epoch/jumlah update | 400 |
| Seed | 84 |
| Kriteria pemeriksaan | Relative error $<10^{-5}$; loss XOR $<0.1$ dan empat prediksi benar |

Variabel yang dibuat sama adalah data, arsitektur, learning rate, jumlah epoch, loss, dan seed. Variabel yang dianalisis adalah kesalahan loop yang diperbaiki secara bertahap.

### 2.3 Lingkungan eksekusi

```text
Python     : 3.14.5
PyTorch    : 2.14.0+cpu
NumPy      : 2.5.3
Device     : CPU
Runtime    : Lokal, VS Code Jupyter
```

## 3. Implementasi dan Pemeriksaan Kebenaran

| Pemeriksaan | Nilai yang diharapkan | Hasil aktual | Status |
|---|---:|---:|---|
| Forward pass Kasus 1 | $z^{(1)}=[1.5,1]$, logit $2.5$, loss $0.0788897$ | Sesuai | Lulus |
| Gradien manual vs autograd | Selisih maksimum $<10^{-10}$ | $0.00$ untuk semua parameter | Lulus |
| Gradient checking | 9 komponen, relative error $<10^{-5}$ | Maksimum $1.0045\times10^{-10}$ | Lulus |
| Training XOR final | Loss $<0.1$, 4 prediksi benar | Loss $0.0319$, prediksi `[0, 1, 1, 0]` | Lulus |

Hasil ini menunjukkan bahwa implementasi forward dan backward konsisten. Perbedaan finite difference sangat kecil dan berada jauh di bawah ambang. Pada PyTorch modern, baseline rusak memunculkan error karena `optimizer.step()` dilakukan sebelum `backward()` selesai; gejala ini juga menegaskan bahwa urutan operasi training penting.

## 4. Hasil Eksperimen

### 4.1 Tabel hasil utama

| Run | Perubahan utama | Loss awal | Loss akhir | Prediksi benar | Catatan |
|---|---|---:|---:|---:|---|
| baseline rusak | Sigmoid sebelum `BCEWithLogitsLoss`, step sebelum backward, tanpa zeroing, tanpa ReLU | 0.7204 | 0.7204 | 0/4 | Error inplace pada PyTorch modern |
| perbaikan-2 | Backward sebelum step | 0.7204 | 0.6963 | 2/4 | Masih tanpa zeroing dan ReLU |
| perbaikan-3 | Tambah `zero_grad()` | 0.7204 | 0.6933 | 2/4 | Masih tanpa non-linearitas |
| perbaikan-4 | Tambah ReLU | 0.7084 | 0.4971 | 3/4 | Tahap diagnosis bertahap |
| final | Semua perbaikan, inisialisasi XOR deterministik | 0.6931 | 0.0319 | 4/4 | Lulus pemeriksaan |

Gradient checking lengkap tersedia pada `notebooks/modul-02/M02_123450084_metrics.csv`, sedangkan hasil diagnosis loop tersedia pada `notebooks/modul-02/M02_123450084_metrics_loop.csv`.

## 5. Analisis dan Pembahasan

| Unsur | Isi |
|---|---|
| Klaim | Gradien manual dan autograd memberikan hasil yang sama. |
| Bukti | Selisih maksimum seluruh parameter adalah $0.00$; relative error numerik maksimum $1.0045\times10^{-10}$. |
| Penalaran | Forward graph dan aturan rantai yang digunakan sama, sementara finite difference hanya menambahkan galat aproksimasi dan pembulatan. |

Hipotesis pertama dan kedua didukung oleh hasil angka. ReLU diperlukan karena dua layer linear tanpa aktivasi tetap ekuivalen dengan transformasi linear dan tidak dapat memodelkan XOR. Kesalahan `zero_grad()` menyebabkan gradien terakumulasi, sedangkan `BCEWithLogitsLoss` sudah mengandung sigmoid sehingga inputnya harus berupa logit mentah. Hasil bertahap menunjukkan bahwa memperbaiki satu kesalahan saja belum cukup: loss tahap perbaikan-4 masih $0.4971$ dan hanya 3 dari 4 titik yang benar. Setelah seluruh loop dan inisialisasi dikendalikan, loss turun menjadi $0.0319$.

## 6. Jawaban Pertanyaan Modul

1. **Mengapa turunan BCE-with-logits terhadap logit berbentuk $p-y$?**  
   Turunan BCE terhadap probabilitas saja menghasilkan bagian seperti $-y/p$. Setelah dikalikan turunan sigmoid dan digabung dengan suku kelas negatif, turunan lengkap terhadap logit $z$ menyederhana menjadi $p-y$.

2. **Gradien mana yang menjadi nol jika komponen $z^{(1)}$ negatif?**  
   Turunan ReLU untuk komponen negatif adalah nol. Akibatnya komponen gradien pada $z^{(1)}$, baris terkait pada $W^{(1)}$, bias terkait, dan jalur terkait pada $W^{(2)}$ menjadi nol.

3. **Apa perbedaan `backward()` dan `optimizer.step()`?**  
   `backward()` menghitung gradien dan menyimpannya pada `.grad`. `optimizer.step()` menggunakan gradien tersebut untuk memperbarui parameter. `zero_grad()` diperlukan sebelum iterasi berikutnya agar gradien tidak terakumulasi.

## 7. Kesimpulan dan Keterbatasan

### 7.1 Kesimpulan

Praktikum berhasil menunjukkan bahwa backpropagation manual dan PyTorch autograd menghasilkan gradien yang sama. Gradient checking sembilan komponen lulus dengan relative error maksimum $1.0045\times10^{-10}$. Training loop final menghasilkan loss $0.0319$ dan empat prediksi XOR benar. Kesalahan paling penting adalah urutan `backward()` sebelum `optimizer.step()`, pemanggilan `zero_grad()`, penggunaan logit mentah pada BCE-with-logits, dan penyisipan aktivasi non-linear.

### 7.2 Keterbatasan

- Eksperimen memakai dataset sintetis yang sangat kecil, sehingga hasilnya tidak menggambarkan generalisasi pada data nyata.
- Hanya satu seed individual, yaitu 84, yang digunakan; performa dapat berbeda pada inisialisasi lain.
- Tidak ada validation atau test set karena protokol Modul 2 memakai satu batch XOR penuh.

### 7.3 Tindak lanjut

Eksperimen paling bernilai berikutnya adalah mengulang training XOR pada beberapa seed dan membandingkan keberhasilan konvergensi. Hal ini akan mengukur sensitivitas hasil terhadap inisialisasi parameter.

## Referensi

1. PyTorch Documentation. *BCEWithLogitsLoss*. https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html
2. PyTorch Documentation. *Automatic Differentiation*. https://pytorch.org/docs/stable/autograd.html

## Pernyataan Orisinalitas

Saya menyatakan bahwa kode, eksperimen, analisis, dan laporan ini merupakan pekerjaan individual. Semua sumber eksternal telah dicantumkan.

**Nama:** Aisyah Musfirah  
**Tanggal:** 2026-09-23

## Checklist Sebelum Mengumpulkan

- [x] Identitas, seed, device, dan versi library telah diisi.
- [x] Protokol dan hasil eksperimen telah dijelaskan.
- [x] Tabel hasil konsisten dengan file metrics.
- [x] Notebook lulus pemeriksaan forward, backward, gradient checking, dan XOR.
- [ ] Laporan diekspor menjadi PDF maksimal 2 halaman.
- [ ] Nama file laporan diganti menjadi `M02_123450084.md` dan PDF menjadi `M02_123450084.pdf`.
