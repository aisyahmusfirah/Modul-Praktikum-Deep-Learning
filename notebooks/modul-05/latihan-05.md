# Latihan Mandiri Modul 05: Varian CNN berdasarkan NIM

**NIM:** 123450084  
**Dataset:** Fashion-MNIST  
**Seed:** 84

## Prediksi

Digit terakhir NIM adalah 4, sehingga kernel Conv2d pertama diubah dari `3x3` menjadi `5x5` dengan padding 2. Untuk input `1x28x28`, ukuran feature map tetap `28x28`.

- Parameter Conv pertama: `1 x 32 x 5 x 5 + 32 = 832`, bertambah 512 dari baseline.
- Parameter seluruh model: `422,154`.
- Perkalian per citra: Conv pertama `627,200`, Conv kedua `3,612,672`, Linear pertama `401,408`, Linear terakhir `1,280`; total `4,642,560`.
- Receptive field keluaran setelah blok kedua: `12x12`.

## Hasil dan perbandingan

| Metrik | Prediksi | Hasil anatomi | Cocok |
|---|---:|---:|:---:|
| Parameter | 422,154 | 422,154 | Ya |
| Perkalian per citra | 4,642,560 | 4,642,560 | Ya |
| Receptive field | 12x12 | 12x12 | Ya |

Padding 2 menjaga bentuk keluaran Conv pertama tetap `28x28`; karena itu jumlah kanal dan ukuran layer sesudahnya tidak perlu diubah. Layer konfigurasi yang berubah hanya Conv2d pertama. Nilai receptive field pada MaxPool pertama, Conv kedua, dan MaxPool kedua bertambah menjadi 6, 10, dan 12, meskipun bentuk tensor tetap sama.
