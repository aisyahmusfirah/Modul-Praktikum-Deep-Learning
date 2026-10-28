## Prediksi Sebelum  Hasil

**Validation loss lebih rendah:** Batch 32 (lebih banyak update → konvergensi lebih halus)
**Lebih cepat per epoch:** Batch 512 (update per epoch jauh lebih sedikit)

---

## Hasil Aktual dari Bagian E

| Batch | n_update | val_loss | runtime (s) | runtime per epoch (s) |
|----:|----:|----:|----:|----:|
| 32 | 1.875 | 0.4282 | 2.2144 | 0.443 |
| 128 | 470 | 0.4103 | 0.9998 | 0.200 |
| 512 | 120 | 0.4617 | 0.7594 | 0.152 |

---

## Analisis

**Mengapa batch 32 = 1.875 update vs batch 512 = 120 update?**

Matematika sederhana:
- Training set: 12.000 samples
- **Batch 32:** 12.000 ÷ 32 = 375 update/epoch × 5 epoch = **1.875 update total**
- **Batch 512:** 12.000 ÷ 512 = 23-24 update/epoch × 5 epoch = **~120 update total**

Batch 32 melakukan **15x lebih banyak update** karena setiap batch lebih kecil, weight diubah lebih sering.

---

## Prediksi vs Hasil Aktual

| Aspek | Prediksi | Hasil Aktual | Cocok? |
|---|---|---|---|
| Val loss terendah | Batch 32 | Batch 128 (0.4103) | Tidak |
| Val loss batch 32 | Baik | 0.4282 (lebih tinggi) | Tidak |
| Tercepat/epoch | Batch 512 | Batch 512 (0.152s) | Ya |
| Urutan kecepatan | 512 > 128 > 32 | 512 (0.152) > 128 (0.200) > 32 (0.443) | Ya |

---

## Mengapa Prediksi Salah?

Saya memprediksi batch 32 punya val loss terbaik, tapi hasilnya **batch 128 justru lebih baik (0.4103 vs 0.4282)**.

**Penjelasan:**
1. **Lebih banyak update ≠ lebih baik.** Batch 32 membuat 1.875 update, tapi tiap update punya **noisy gradient** (derau tinggi). Kebisingan ini bisa membantu escape local minima, tapi juga bisa membuat konvergensi tidak stabil.

2. **Batch 128 adalah sweet spot.** 470 update cukup banyak untuk konvergensi halus, tapi noise gradien masih moderat.

3. **Batch 512 terlalu besar.** Hanya 120 update → gradient terlalu smooth/stabil, bisa terjebak local minima. Hasil terburuk (0.4617).

**Kesimpulan:** Lebih banyak update berguna hanya jika anggaran **epoch** tidak terbatas. Dalam 5 epoch tetap, batch 128 (waktu 1s, 470 update) mencapai keseimbangan terbaik antara update frequency dan per-update stability.
