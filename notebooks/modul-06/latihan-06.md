# Latihan Mandiri Modul 06: Dampak Augmentasi Agresif

## Identitas Praktikan

| Komponen | Isian |
|---|---|
| Nama | Aisyah Musfirah |
| NIM | 123450084 |
| Kelas | RA |
| Modul | M06 - CNN Lanjutan dan Transfer Learning |
| Tanggal | 2026-10-28 |
| Seed | 84 |
| Dataset | Oxford-IIIT Pet, split resmi `trainval` |
| Kelas yang dipakai | Abyssinian, American Bulldog, American Pit Bull Terrier, Basset Hound |

## Pertanyaan dan Tujuan

Membandingkan augmentasi ringan yang sudah digunakan pada notebook (`RandomResizedCrop` dengan `scale=(0.8, 1.0)` dan `RandomHorizontalFlip`) dengan augmentasi agresif: rotasi acak dari -45° sampai +45° dan `RandomResizedCrop` dengan `scale=(0.3, 1.0)`. Transformasi validasi tetap bersih/tanpa augmentasi; perubahan hanya diterapkan ke split latih.

## Prediksi Sebelum Eksperimen

Saya memprediksi akurasi validasi augmentasi agresif akan **lebih rendah** daripada augmentasi ringan. Crop dengan skala minimum 0,3 dapat membuang sebagian besar objek atau bagian pembeda, sedangkan rotasi ±45° dapat menghasilkan orientasi yang tidak lazim. Perubahan ini berisiko mengubah informasi yang relevan bagi label, bukan sekadar variasi tampilan.

Prediksi ini bukan kepastian: bila data latih sedikit dan kelas tetap sama saat objek diputar atau sebagian terpotong, augmentasi agresif mungkin membantu generalisasi. Arah akhirnya harus ditentukan dari validasi pada split dan protokol yang sama.

## Kelas yang Berisiko Kehilangan Ciri Penentu

Pada empat kelas yang diuji, augmentasi ini berisiko menghapus atau mengaburkan:

- **Abyssinian:** bentuk wajah/telinga atau pola bulu yang terlihat pada bagian kecil citra dapat hilang ketika crop mengambil hanya sebagian kepala atau tubuh.
- **American Bulldog vs American Pit Bull Terrier:** bentuk kepala dan moncong yang membantu membedakan ras dapat terpotong; crop ekstrem juga dapat menghilangkan proporsi tubuh.
- **Basset Hound:** telinga panjang yang terkulai dan siluet tubuh berkaki pendek dapat hilang bila crop hanya mencakup area lokal.

Secara umum, spesies burung/tumbuhan juga rentan bila paruh, pola sayap, bentuk daun, atau bunga adalah ciri kelas. Kelas berorientasi kanonis atau label berbasis arah dapat terdampak oleh rotasi 45°.

Jika bagian pembeda terhapus, label tetap sama walau bukti visual yang mendukung label tersebut sudah tidak ada. Ini dapat menambahkan noise pada data latih.

## Rencana Perbandingan

Untuk mengisolasi dampak augmentasi, kedua run harus memakai dataset dan indeks split yang sama, seed, arsitektur/bobot awal, optimizer, learning rate, batch size, jumlah epoch, dan metode evaluasi yang sama. Satu-satunya perbedaan adalah transformasi split latih. Akurasi validasi dihitung dari citra tanpa augmentasi setelah setiap epoch; test set tidak digunakan untuk memilih konfigurasi.

| Run | Transformasi latih |
|---|---|
| Ringan | `RandomResizedCrop(scale=(0.8, 1.0))`, `RandomHorizontalFlip` |
| Agresif | `RandomResizedCrop(scale=(0.3, 1.0))`, `RandomRotation(degrees=45)`, `RandomHorizontalFlip` |

Kedua pipeline memakai ukuran crop dan normalisasi yang sama dengan transformasi evaluasi dari bobot pralatih. Rotasi berlaku acak pada rentang -45° hingga +45°. Keduanya menggunakan ResNet18 pralatih ImageNet dengan backbone dibekukan dan hanya head klasifikasi dilatih, Adam (`lr=0.001`), batch size 32, 5 epoch, dan seed 84.

## Hasil

Empat kelas diambil hanya dari split resmi `trainval`, masing-masing 100 citra. Pembagian terstratifikasi 70%/15%/15% menghasilkan 280 citra latih, 60 validasi, dan 60 holdout internal. Validasi memakai transformasi evaluasi tanpa augmentasi; holdout internal tidak dievaluasi. Split resmi `test` tidak digunakan sama sekali.

Karena hanya memakai split resmi `trainval`, jumlah 100 citra per kelas berada di bawah syarat minimal 120 citra per kelas pada starter notebook. Saya mempertahankan pemisahan resmi dan tidak mengambil citra dari split `test` hanya untuk memenuhi ambang tersebut. Ini merupakan batasan/deviansi protokol yang perlu diperhatikan saat menafsirkan hasil.

Lingkungan: Python 3.14.3, PyTorch 2.14.0+cpu, torchvision 0.29.0+cpu, device CPU. Kode eksperimen tersedia di [`eksperimen_augmentasi.py`](./eksperimen_augmentasi.py).

| Metrik | Augmentasi ringan | Augmentasi agresif |
|---|---:|---:|
| Akurasi validasi akhir (epoch 5) | 95,00% | 95,00% |
| Loss validasi akhir (epoch 5) | 0,2102 | 0,2459 |
| Akurasi validasi terbaik | 95,00% (epoch 3) | 95,00% (epoch 5) |

Akurasi akhir sama (selisih **0 poin persentase**), tetapi loss validasi run agresif lebih tinggi 0,0358. Run ringan mencapai akurasi 95% pada epoch 3, sedangkan run agresif baru mencapainya pada epoch 5; selama epoch 1–4 akurasi run agresif tertinggal.

## Kesimpulan

Prediksi bahwa akurasi validasi akhir akan lebih rendah **tidak terkonfirmasi** pada eksperimen ini: kedua run berakhir di 95%. Namun, augmentasi agresif belajar lebih lambat pada awal training dan berakhir dengan loss lebih tinggi, yang konsisten dengan kesulitan tambahan akibat crop/rotasi. Dengan hanya 60 citra validasi, satu seed, dan backbone beku, hasilnya belum cukup untuk menyatakan kedua augmentasi setara atau menentukan dampak umum. Pengulangan dengan beberapa seed serta evaluasi tambahan diperlukan.
