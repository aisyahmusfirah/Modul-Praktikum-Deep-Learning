# Latihan Mandiri Modul 08: Prediksi GRU dan LSTM

## Identitas

| Komponen | Isian |
|---|---|
| Nama | Aisyah Musfirah |
| NIM | 123450084 |
| Modul | M08 — LSTM dan GRU |
| Tanggal | 2026-11-11 |

## Prediksi sebelum eksperimen

Saya membandingkan GRU dengan anggaran parameter encoder + head yang paling mendekati LSTM ber-hidden size 128. Mengikuti notebook, embedding (ukuran 100) tidak dihitung dalam anggaran ini; jumlah kelas adalah 4.

Rumus parameter encoder adalah `G × H × (E + H + 2)`, dengan `G=4` untuk LSTM dan `G=3` untuk GRU. Parameter head adalah `H × 4 + 4`.

| Model | Hidden size | Parameter encoder | Parameter head | Encoder + head |
|---|---:|---:|---:|---:|
| LSTM (acuan) | 128 | 117.760 | 516 | 118.276 |
| GRU (paling dekat) | **153** | 117.045 | 616 | **117.661** |

GRU dengan hidden size 153 paling mendekati target. Selisihnya adalah `117.661 − 118.276 = −615` parameter, atau `100 × (117.661 − 118.276) / 118.276 = −0,52%`. Jadi, GRU memiliki sekitar **0,52% lebih sedikit** parameter encoder + head daripada LSTM acuan.

Saya memprediksi waktu per epoch GRU akan **sedikit lebih kecil** daripada LSTM. Alasan yang dapat diuji: perkiraan operasi perkalian matriks gerbang per token, `G × H × (E + H)`, adalah 116.127 untuk GRU (`3 × 153 × (100 + 153)`) dan 116.736 untuk LSTM (`4 × 128 × (100 + 128)`), sekitar 0,52% lebih sedikit pada GRU. Prediksi ini dapat diuji dengan membandingkan `seconds_per_epoch` kedua model pada dataset, batch, packing, perangkat, dan protokol training yang sama. Selisih hitungan operasi yang kecil berarti overhead implementasi dan pengukuran dapat membuat waktu aktual hampir sama atau bahkan membalikkan urutannya.

## Hasil dan perbandingan

Belum ada hasil waktu aktual untuk pasangan GRU hidden size 153 dan LSTM hidden size 128 pada catatan latihan ini; notebook perlu dijalankan dengan kedua konfigurasi dan protokol yang sama untuk menguji prediksi waktu tersebut. Prediksi jumlah parameter di atas merupakan hitungan dari rumus notebook, bukan hasil training.
