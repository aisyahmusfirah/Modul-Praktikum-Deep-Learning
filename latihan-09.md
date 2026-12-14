# Catatan Latihan Mandiri Modul 09

| Komponen | Isian |
|---|---|
| Nama | Aisyah Musfirah |
| NIM | 123450084 |
| Kelas | RA |
| Tanggal | 2026-11-18 |
| Device | CPU |

## Prediksi sebelum menjalankan kode

Dengan d_model=100 tetap, jumlah parameter encoder seharusnya identik untuk 1, 2, 4, dan 10 head. Proyeksi query, key, value, dan output tetap memetakan vektor berdimensi 100; jumlah head hanya membagi dimensi itu menjadi d_k=100/h. Saya menduga empat head mungkin lebih cepat karena pembagian kerja antarkepala, sedangkan satu dan sepuluh head dapat lebih lambat karena pemrosesan head atau overhead kernel. Perbedaan waktu tidak harus berbanding lurus dengan jumlah head, sehingga perlu diukur.

## Hasil aktual

Pengukuran memakai Transformer tanpa pelatihan ulang, batch 64, panjang 60, satu pemanasan, dan median 30 forward pass.

| Jumlah head | d_k | Parameter encoder | Parameter total | Waktu median forward (ms) |
|---:|---:|---:|---:|---:|
| 1 | 100 | 76.075 | 1.269.179 | 2.784 |
| 2 | 50 | 76.075 | 1.269.179 | 3.912 |
| 4 | 25 | 76.075 | 1.269.179 | 3.569 |
| 10 | 10 | 76.075 | 1.269.179 | 7.186 |

## Perbandingan dengan prediksi

Prediksi jumlah parameter sama terkonfirmasi: encoder dan model keseluruhan mempunyai jumlah parameter identik untuk keempat pilihan head. Hal ini terjadi karena proyeksi multi-head tetap mempunyai lebar total d_model, bukan menambahkan matriks proyeksi baru untuk setiap head.

Prediksi bahwa empat head akan lebih cepat tidak terkonfirmasi. Satu head justru tercepat (2.784 ms), disusul empat head (3.569 ms), dua head (3.912 ms), dan sepuluh head paling lambat (7.186 ms). Pengukuran ini menunjukkan adanya pengaruh bentuk operasi dan overhead implementasi, tetapi tidak membuktikan bahwa jumlah head merupakan satu-satunya penyebab. Pengujian lanjutan dapat mengulang median setelah mengendalikan jumlah thread dan beban CPU.
