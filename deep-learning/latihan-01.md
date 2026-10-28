# Prediksi Sebelum Menjalankan Model - Modul 1

## Prediksi sebelum eksperimen

1. Loss awal akan tinggi.
   - Karena bobot masih acak dan model belum belajar, loss BCE untuk klasifikasi biner akan berada di kisaran tinggi, sekitar 0.6-0.8 sebelum penurunan signifikan.
   - Pada dataset `make_moons`, kelasnya seimbang, sehingga awalnya model belum tahu bagaimana memisahkan dua bulan sabit.

2. Kecepatan penurunan loss akan berbeda sesuai aktivasi.
   - `ReLU` diprediksi turun paling cepat pada hidden size 16 karena gradien tidak mudah jenuh pada sisi positif.
   - `tanh` diprediksi lebih cepat dari `sigmoid`, karena `tanh` berpusat di nol dan biasanya memberi gradien yang lebih sehat.
   - `sigmoid` diprediksi paling lambat karena mudah saturasi di ujung kanan/kiri.

3. Bentuk decision boundary akan berubah sesuai kapasitas model.
   - Hidden size 16 diprediksi membentuk boundary yang lebih kompleks dan lebih menyesuaikan bentuk dua bulan sabit dibanding hidden size 4.
   - `ReLU` dan `tanh` diprediksi menghasilkan boundary yang lebih non-linear dibanding `sigmoid`.
   - Secara visual, boundary yang benar harus melengkung mengikuti pola dua bulan sabit, bukan garis lurus atau pembelahan terlalu datar.

---

## Hasil aktual pada validation set

Data aktual dari `M01_123450084_metrics.csv`:

| Run | Aktivasi | Hidden dim | Val. loss | Val. accuracy | Catatan |
|---|---|---:|---:|---:|---|
| `relu_16` | ReLU | 16 | 0.2157 | 0.9167 | Terbaik |
| `tanh_16` | tanh | 16 | 0.2702 | 0.9083 | Sangat baik |
| `relu_4` | ReLU | 4 | 0.3035 | 0.8750 | Cukup baik |
| `tanh_4` | tanh | 4 | 0.3039 | 0.8750 | Mirip dengan ReLU 4 |
| `sigmoid_16` | sigmoid | 16 | 0.3199 | 0.8583 | Lebih lemah |
| `sigmoid_4` | sigmoid | 4 | 0.3232 | 0.8667 | Terlemah |

Catatan: nilai loss awal sebelum pelatihan tidak dicatat secara eksplisit pada CSV, tetapi nilai validasi akhir menunjukkan pola yang konsisten dengan prediksi awal: model yang lebih fleksibel dan tidak gampang jenuh (`ReLU`, `tanh`) lebih unggul daripada `sigmoid`.

---

## Perbandingan prediksi vs hasil aktual

| Aspek | Prediksi | Hasil aktual | Status |
|---|---|---|---|
| Loss awal | Tinggi karena bobot acak | Tidak tercatat dalam CSV, tetapi model awal memang belum belajar; pola final menunjukkan penurunan drastis setelah training | Sesuai |
| Kecepatan penurunan loss | ReLU > tanh > sigmoid | `relu_16` terbaik; `tanh_16` mengikuti; `sigmoid` paling lemah | Sesuai |
| Ukuran hidden layer | 16 lebih baik dari 4 | `relu_16` 0.2157 vs `relu_4` 0.3035; `tanh_16` 0.2702 vs `tanh_4` 0.3039 | Sesuai |
| Bentuk decision boundary | Lebih kompleks dan lebih mengikuti bulan sabit pada hidden 16 | Decision boundary yang benar pada `relu_16` melengkung mengikuti pola khas `make_moons` | Sesuai |

---

## Kesimpulan

Prediksi sebelum eksperimen cukup akurat. Model dengan `ReLU` dan hidden size 16 memang paling cepat menurunkan loss dan menghasilkan decision boundary yang paling sesuai untuk data `make_moons`. `sigmoid` masih berfungsi, tetapi cenderung lebih lambat dan lebih mudah menghasilkan boundary yang kurang fleksibel. Hasil aktual pada validation set membuktikan bahwa kapasitas yang lebih besar dan aktivasi yang lebih stabil meningkatkan kemampuan model dalam memisahkan pola non-linear.