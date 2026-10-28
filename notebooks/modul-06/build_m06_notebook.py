import nbformat as nbf
from pathlib import Path

cells = [
    nbf.v4.new_markdown_cell(
        """# Modul 6: CNN Lanjutan dan Transfer Learning

**Nama:** Aisyah Musfirah  
**NIM:** 123450084  
**Kelas:** RA  
**Tanggal:** 2026-10-28  
**Sumber dataset:** Oxford-IIIT Pet, empat kelas dipilih dari split resminya dan disusun sebagai ImageFolder di `data/raw/transfer/`.

Notebook ini melengkapi `starter-mahasiswa.ipynb`. Anggaran tiap run strategi adalah lima epoch, batch 32, seed dan split identik."""
    ),
    nbf.v4.new_markdown_cell(
        """## A. Pre-lab

1. Normalisasi mengikuti mean dan standar deviasi ImageNet agar input sesuai distribusi yang diharapkan bobot pralatih.
2. Pada layer beku, autograd tidak menyimpan gradien parameter; pembaruan berhenti di batas layer beku sehingga backward lebih hemat.
3. `Linear(512, 5)` memiliki `512 × 5 + 5 = 2.565` parameter termasuk bias.
4. Learning rate fine-tuning lebih kecil agar bobot pralatih tidak berubah drastis sebelum beradaptasi ke dataset kecil."""
    ),
    nbf.v4.new_code_cell(
        """import copy
import platform
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights, resnet18

NIM = "123450084"
SEED = int(NIM[-4:])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH, EPOCH = 32, 5
torch.set_num_threads(min(4, torch.get_num_threads()))

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(SEED)
pd.set_option("display.precision", 4)
print({
    "nama": "Aisyah Musfirah", "nim": NIM, "kelas": "RA",
    "tanggal": "2026-10-28", "python": platform.python_version(),
    "torch": torch.__version__, "device": str(DEVICE), "seed": SEED,
})"""
    ),
    nbf.v4.new_markdown_cell("## B. Bobot pralatih dan transformasi masukan"),
    nbf.v4.new_code_cell(
        """bobot = ResNet18_Weights.IMAGENET1K_V1
tf_eval = bobot.transforms()
MEAN, STD = tf_eval.mean, tf_eval.std
SISI = tf_eval.crop_size[0]
tf_aug = T.Compose([
    T.RandomResizedCrop(SISI, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])
print(tf_eval)
print("crop:", SISI, "| mean:", MEAN, "| std:", STD)
assert list(MEAN) == [0.485, 0.456, 0.406]"""
    ),
    nbf.v4.new_markdown_cell(
        """## Dataset dan split stratifikasi

Split 70% latih, 15% validasi, dan 15% test dibuat satu kali dari folder berlabel. Objek dataset validasi/test selalu memakai `tf_eval`, bukan transformasi augmentasi."""
    ),
    nbf.v4.new_code_cell(
        """ROOT = Path("../../data/raw/transfer")
if not ROOT.exists():
    ROOT = Path("data/raw/transfer")
ds_aug = ImageFolder(ROOT, transform=tf_aug)
ds_polos = ImageFolder(ROOT, transform=tf_eval)
KELAS = ds_polos.classes
y = np.asarray(ds_polos.targets)
idx_latih, idx_sisa = train_test_split(
    np.arange(len(y)), train_size=0.70, stratify=y, random_state=SEED
)
idx_val, idx_uji = train_test_split(
    idx_sisa, train_size=0.50, stratify=y[idx_sisa], random_state=SEED
)
ds_latih = Subset(ds_aug, idx_latih)
ds_val = Subset(ds_polos, idx_val)
ds_uji = Subset(ds_polos, idx_uji)
print(f"kelas ({len(KELAS)}): {KELAS}")
print(f"latih {len(ds_latih)}  validasi {len(ds_val)}  test {len(ds_uji)}")
print("citra per kelas:", np.bincount(y).tolist())
assert len(KELAS) >= 4
assert np.bincount(y).min() >= 120
assert ds_val.dataset is ds_polos and ds_uji.dataset is ds_polos
assert ds_latih.dataset is ds_aug"""
    ),
    nbf.v4.new_markdown_cell("## C. Head klasifikasi dan hitungan parameter"),
    nbf.v4.new_code_cell(
        """K = len(KELAS)

def buat_model(pralatih=True):
    seed_everything(SEED)
    model = resnet18(weights=bobot if pralatih else None)
    model.fc = nn.Linear(model.fc.in_features, K)
    return model.to(DEVICE)

model = buat_model()
total = sum(p.numel() for p in model.parameters())
head = sum(p.numel() for p in model.fc.parameters())
layer4 = sum(p.numel() for p in model.layer4.parameters())
print(f"parameter total         : {total:,}")
print(f"parameter head          : {head:,} ({100 * head / total:.3f}%)")
print(f"layer4 + head           : {layer4 + head:,} ({100 * (layer4 + head) / total:.1f}%)")
assert head == 512 * K + K"""
    ),
    nbf.v4.new_markdown_cell(
        """## D. Pembekuan: dua bukti untuk frozen dan partial

Bukti 1 adalah pola `requires_grad`; bukti 2 membandingkan bobot layer1 yang seharusnya beku, sebelum dan sesudah satu langkah optimizer yang hanya menerima parameter terbuka."""
    ),
    nbf.v4.new_code_cell(
        """def bekukan(model, strategi):
    for parameter in model.parameters():
        parameter.requires_grad = False
    if strategi == "frozen":
        modules = [model.fc]
    elif strategi == "partial":
        modules = [model.layer4, model.fc]
    elif strategi in ("full", "scratch"):
        modules = [model]
    else:
        raise ValueError(f"Strategi tidak dikenal: {strategi}")
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True
    return model

def n_terlatih(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

for strategi in ("frozen", "partial", "full", "scratch"):
    check_model = bekukan(buat_model(pralatih=strategi != "scratch"), strategi)
    print(f"{strategi:>8}: {n_terlatih(check_model):>11,} parameter")

def verifikasi_beku(strategi):
    check_model = bekukan(buat_model(), strategi)
    frozen_before = check_model.layer1[0].conv1.weight.detach().clone()
    check_model.eval()
    check_model.fc.train()
    if strategi == "partial":
        check_model.layer4.train()
    optimizer = torch.optim.Adam(
        [p for p in check_model.parameters() if p.requires_grad], lr=1e-3
    )
    xb, yb = next(iter(DataLoader(ds_latih, batch_size=4, shuffle=False)))
    optimizer.zero_grad(set_to_none=True)
    nn.CrossEntropyLoss()(check_model(xb.to(DEVICE)), yb.to(DEVICE)).backward()
    optimizer.step()
    delta = (check_model.layer1[0].conv1.weight.detach() - frozen_before).abs().max().item()
    print(f"{strategi}: requires_grad dan delta bobot layer1 = {delta:.2e}")
    assert delta == 0.0
    return delta

bukti_beku = {name: verifikasi_beku(name) for name in ("frozen", "partial")}
assert n_terlatih(bekukan(buat_model(), "frozen")) == head"""
    ),
    nbf.v4.new_markdown_cell(
        """Layer beku perlu dikeluarkan dari optimizer; optimizer dengan momentum/weight decay atau state momentum lama dapat mengubah parameter yang masih terdaftar. Untuk evaluasi pembekuan di atas, `layer1` tidak memiliki gradien dan tidak berubah setelah optimizer step."""
    ),
    nbf.v4.new_markdown_cell("## E. Empat run strategi pada anggaran yang sama"),
    nbf.v4.new_code_cell(
        """def loader(dataset, batch, shuffle):
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(
        dataset, batch_size=batch, shuffle=shuffle,
        generator=generator if shuffle else None, num_workers=0
    )

@torch.no_grad()
def evaluasi(model, dataset):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct = 0.0, 0
    for xb, yb in loader(dataset, 64, False):
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        total_loss += criterion(logits, yb).item()
        correct += (logits.argmax(1) == yb).sum().item()
    return total_loss / len(dataset), correct / len(dataset)

def set_mode_for_strategy(model, strategy):
    model.train()
    if strategy == "frozen":
        model.eval()
        model.fc.train()
    elif strategy == "partial":
        model.eval()
        model.layer4.train()
        model.fc.train()

def jalankan(strategi, lr, label, train_transform, aug_label, epoch=EPOCH):
    model = bekukan(buat_model(pralatih=strategi != "scratch"), strategi)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    criterion = nn.CrossEntropyLoss()
    ds_aug.transform = train_transform
    train_loader = loader(ds_latih, BATCH, True)
    validation_history = {"val_loss": [], "val_acc": []}
    epoch_seconds = []
    for current_epoch in range(epoch):
        start = time.perf_counter()
        set_mode_for_strategy(model, strategi)
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            criterion(model(xb), yb).backward()
            optimizer.step()
        val_loss, val_acc = evaluasi(model, ds_val)
        validation_history["val_loss"].append(val_loss)
        validation_history["val_acc"].append(val_acc)
        epoch_seconds.append(time.perf_counter() - start)
        print(f"{label} epoch {current_epoch + 1}: val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
    train_loss, _ = evaluasi(model, ds_latih)
    val_loss, val_acc = validation_history["val_loss"][-1], validation_history["val_acc"][-1]
    note = (
        "backbone ImageNet dibekukan; hanya fc dilatih" if strategi == "frozen"
        else "layer1-layer3 dibekukan; layer4 dan fc dilatih" if strategi == "partial"
        else "inisialisasi acak; semua parameter dilatih" if strategi == "scratch"
        else "bobot ImageNet; semua parameter dilatih"
    )
    record = {
        "run_id": label, "seed": SEED, "strategi": strategi,
        "bobot_awal": "acak" if strategi == "scratch" else "ImageNet1K_V1",
        "parameter_total": total, "parameter_terlatih": n_terlatih(model),
        "learning_rate": lr, "augmentasi": aug_label,
        "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc,
        "gap": val_loss - train_loss,
        "detik_per_epoch": float(np.mean(epoch_seconds)),
        "catatan": note,
    }
    return model, validation_history, record

strategi_specs = [
    ("scratch", 1e-3, "from-scratch"),
    ("frozen", 1e-3, "frozen-backbone"),
    ("partial", 1e-4, "partial-layer4"),
    ("full", 1e-4, "full-finetune"),
]
hasil, kurva, model_simpan = [], {}, {}
for strategy, learning_rate, label in strategi_specs:
    trained, history, record = jalankan(
        strategy, learning_rate, label, tf_aug, "ringan"
    )
    hasil.append(record)
    kurva[label] = history
    model_simpan[label] = trained
strategi_table = pd.DataFrame(hasil)
display(strategi_table[[
    "run_id", "strategi", "parameter_terlatih", "learning_rate",
    "train_loss", "val_loss", "val_acc", "gap", "detik_per_epoch"
]])
assert len(hasil) == 4"""
    ),
    nbf.v4.new_code_cell(
        """fig, ax = plt.subplots(figsize=(8, 4))
for label, history in kurva.items():
    ax.plot(range(1, EPOCH + 1), history["val_acc"], marker="o", label=label)
ax.set(xlabel="Epoch", ylabel="Validation accuracy", title="Empat strategi transfer learning")
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()"""
    ),
    nbf.v4.new_markdown_cell(
        """## F. Augmentasi pada strategi terbaik

Strategi ditentukan dari validation loss terendah di empat run Bagian E. Dua run berikut mempertahankan strategi, data, seed, optimizer, budget, dan inisialisasi; yang berubah hanya transformasi train."""
    ),
    nbf.v4.new_code_cell(
        """best_strategy_row = strategi_table.loc[strategi_table["val_loss"].idxmin()]
best_strategy = str(best_strategy_row["strategi"])
best_lr = float(best_strategy_row["learning_rate"])
print("strategi terbaik Bagian E:", best_strategy)

tf_noaug = tf_eval
tf_light = T.Compose([
    T.RandomResizedCrop(SISI, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])
for aug_label, transform in [("tanpa", tf_noaug), ("ringan", tf_light)]:
    run_id = f"{best_strategy}-{aug_label}"
    trained, history, record = jalankan(
        best_strategy, best_lr, run_id, transform, aug_label
    )
    hasil.append(record)
    kurva[run_id] = history
    model_simpan[run_id] = trained
ds_aug.transform = tf_aug
tabel = pd.DataFrame(hasil)
display(tabel[[
    "run_id", "strategi", "augmentasi", "val_loss", "val_acc",
    "parameter_terlatih", "detik_per_epoch"
]])
assert len(tabel) == 6"""
    ),
    nbf.v4.new_markdown_cell(
        """## G. Evaluasi test satu kali dan confusion matrix

Model terpilih ditentukan dari validation loss terendah di enam run. Cell ini adalah satu-satunya tempat yang membaca `ds_uji`."""
    ),
    nbf.v4.new_code_cell(
        """selected_row = tabel.loc[tabel["val_loss"].idxmin()]
selected_run = str(selected_row["run_id"])
selected_model = model_simpan[selected_run]
print("run terpilih berdasarkan validation loss:", selected_run)

selected_model.eval()
test_true, test_pred = [], []
test_loader = loader(ds_uji, 64, False)
with torch.no_grad():
    for xb, yb in test_loader:
        logits = selected_model(xb.to(DEVICE))
        test_true.extend(yb.numpy().tolist())
        test_pred.extend(logits.argmax(1).cpu().numpy().tolist())
test_accuracy = float(np.mean(np.asarray(test_true) == np.asarray(test_pred)))
cm = confusion_matrix(test_true, test_pred, labels=np.arange(K))
print(f"akurasi test satu kali: {test_accuracy:.4f} ({sum(a == b for a, b in zip(test_true, test_pred))}/{len(test_true)})")
display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=KELAS)
fig, ax = plt.subplots(figsize=(8, 7))
display.plot(ax=ax, xticks_rotation=45, colorbar=False)
plt.title(f"Confusion matrix: {selected_run}")
plt.tight_layout()
plt.show()

wrong_indices = [i for i, (truth, pred) in enumerate(zip(test_true, test_pred)) if truth != pred]
if len(wrong_indices) < 5:
    raise RuntimeError(f"Hanya {len(wrong_indices)} kesalahan test; tidak dapat menyajikan lima contoh aktual.")
test_positions = ds_uji.indices
error_rows = []
for rank, position in enumerate(wrong_indices[:5], start=1):
    original_index = test_positions[position]
    image_path, true_index = ds_polos.samples[original_index]
    pred_index = test_pred[position]
    error_rows.append({
        "no": rank, "file": Path(image_path).name,
        "label_benar": KELAS[true_index], "prediksi": KELAS[pred_index],
        "penyebab_mungkin": "Ciri visual ras dapat tumpang tindih; pose, crop, pencahayaan, atau latar mungkin menutupi bentuk kepala/telinga/siluet yang membedakan kelas.",
        "path": str(image_path),
    })
errors = pd.DataFrame(error_rows)
display(errors.drop(columns="path"))

fig, axes = plt.subplots(1, 5, figsize=(15, 4))
for ax, row in zip(axes, error_rows):
    image = plt.imread(row["path"])
    ax.imshow(image)
    ax.set_title(f'{row["label_benar"]}\\n→ {row["prediksi"]}', fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.show()"""
    ),
    nbf.v4.new_markdown_cell(
        """## H. Simpan metrics dan jawab lima pertanyaan analisis

Kolom mencakup skema template metrics serta nama kolom eksplisit yang diminta. `test_metric` hanya terisi di baris model yang dipilih; test dievaluasi satu kali."""
    ),
    nbf.v4.new_code_cell(
        """tabel.insert(0, "module", "M06")
tabel.insert(1, "student_id", NIM)
tabel.insert(3, "dataset", "Oxford-IIIT Pet (4 classes)")
tabel.insert(4, "split", "stratified 70/15/15")
tabel.insert(5, "model", "ResNet18")
tabel.insert(6, "optimizer", "Adam")
tabel.insert(9, "batch_size", BATCH)
tabel.insert(10, "epochs", EPOCH)
tabel["val_metric"] = tabel["val_acc"]
tabel["parameters"] = tabel["parameter_total"]
tabel["trainable_parameters"] = tabel["parameter_terlatih"]
tabel["runtime_seconds"] = tabel["detik_per_epoch"] * EPOCH
tabel["device"] = str(DEVICE)
tabel["notes"] = tabel["catatan"]
tabel["test_metric"] = np.nan
tabel.loc[tabel["run_id"] == selected_run, "test_metric"] = test_accuracy
metrics_path = Path(f"M06_{NIM}_metrics.csv")
tabel.to_csv(metrics_path, index=False)
print(f"{len(tabel)} baris tersimpan di {metrics_path.resolve()}")
display(tabel)"""
    ),
    nbf.v4.new_markdown_cell(
        """## Kesimpulan dan rekomendasi

Rekomendasi akhir harus dibaca bersama akurasi validasi/test, detik per epoch, dan jumlah parameter terlatih pada run terpilih. Satu seed dan satu split membatasi generalisasi kesimpulan."""
    ),
]

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.14.3"},
}
output = Path("M06_123450084.ipynb")
nbf.write(notebook, output)
print(output.resolve())
