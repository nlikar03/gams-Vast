# GaMS3-12B-Instruct — inferenca na vast.ai GPU

Navodila za zagon zero-shot klasifikacije z modelom `cjvt/GaMS3-12B-Instruct` na najetem GPU prek storitve [vast.ai](https://vast.ai).

---

## Vsebina mape

```
gams_vastai/
├── gams_infer.py                    # Glavni inference skript
├── requirements.txt                 # Python odvisnosti
├── vzorec_oznacen.xlsx              # Označeni predlogi (testni podatki)
├── komentarji_za_oznacevanje.xlsx   # Označeni komentarji (testni podatki)
├── test_indices_predlogi.csv        # Indeksi testnega seta predlogov
├── test_indices_komentarji.csv      # Indeksi testnega seta komentarjev
└── README.md                        # Ta datoteka
```

---

## 1. Zahteve za GPU

| Parameter | Priporočeno | Minimum |
|-----------|-------------|---------|
| VRAM      | 24 GB       | 16 GB (z 4-bit kvantizacijo) |
| GPU       | RTX 3090 / A100 / RTX 4090 | RTX 3080 16 GB |
| RAM       | 32 GB       | 16 GB |
| Disk      | 40 GB       | 30 GB |

Model je 12B parametrov. S 4-bit NF4 kvantizacijo zasede ~7–8 GB VRAM. Priporočena je instanca z vsaj 24 GB VRAM za udobno delovanje.

---

## 2. Najem GPU na vast.ai

1. Ustvari račun na [vast.ai](https://vast.ai) in dodaj kredit.
2. Pojdi na **Search** → filtriraj:
   - **GPU RAM**: ≥ 16 GB
   - **Disk**: ≥ 40 GB
   - **Image**: `pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime` ali `nvidia/cuda:12.1.0-runtime-ubuntu22.04`
3. Izberi instanco in klikni **Rent**.
4. Ko se instanca zažene, klikni **Connect** → odpre se SSH terminal ali Jupyter.

---

## 3. Prenos datotek na server

### Možnost A: SCP (priporočeno)

```bash
# Iz lokalnega računalnika — zamenjaj <IP> in <PORT>
scp -P <PORT> -r ./gams_vastai/ root@<IP>:/workspace/gams_vastai/
```

### Možnost B: Jupyter file upload

Če imaš Jupyter dostop, uporabi **Upload** v datotečnem brskalniku.

### Možnost C: Git

```bash
# Na serverju
git clone https://github.com/<tvoj-repo>.git
cd <repo>/gams_vastai
```

---

## 4. Namestitev odvisnosti

```bash
cd /workspace/gams_vastai

# Nadgradi pip
pip install --upgrade pip

# Namesti odvisnosti
pip install -r requirements.txt

# Preveri CUDA
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 5. Zagon — dve možnosti

### Možnost A: Zero-shot inferenca (hitro, brez treninga)

```bash
cd /workspace/gams_vastai
python gams_infer.py
```

Skript bo:
1. Prenesel model `cjvt/GaMS3-12B-Instruct` s HuggingFace Hub (~24 GB, enkrat)
2. Naložil podatke iz `.xlsx` in `.csv` datotek
3. Izvedel klasifikacijo za 3 naloge brez fine-tuninga
4. Shranil rezultate v `results/gams3_12b.json`

Pričakovani čas: **20–60 minut**.

---

### Možnost B: QLoRA fine-tuning + inferenca

```bash
cd /workspace/gams_vastai
python gams_lora.py
```

Skript bo za vsako od 3 nalog:
1. Naložil model z 4-bit NF4 kvantizacijo
2. Priložil LoRA adapterje (rank=16, moduli: q/k/v/o_proj)
3. Natreniral adapter na učnem setu (3 epohe)
4. Shranil adapter v `results/lora_adapters_gams/<naloga>/`
5. Izvedel inferenco na testnem setu z naučenim adapterjem
6. Shranil rezultate v `results/gams3_12b_lora.json`

Pričakovani čas: **2–4 ure** (3 naloge × ~45–80 min trening + inferenca).

> **Opomba:** Če se skript prekine med treningom, ga lahko varno zaženeš znova — adapter že shranjene naloge bo preskočil (`if not os.path.exists(adapter_path)`).

#### Razlike LoRA konfiguracije glede na Llama 3B

| Parameter | Llama 3B | GaMS 12B |
|-----------|----------|----------|
| LoRA rank (r) | 8 | 16 |
| lora_alpha | 16 | 32 |
| target_modules | q, v | q, k, v, o |
| learning_rate | 2e-4 | 1e-4 |
| max_grad_norm | — | 0.3 |

---

## 6. Prenos rezultatov

Ko skript konča, prenesi JSON z rezultati na lokalni računalnik:

### SCP
```bash
# Zero-shot rezultati
scp -P <PORT> root@<IP>:/workspace/gams_vastai/results/gams3_12b.json ./results/

# LoRA rezultati
scp -P <PORT> root@<IP>:/workspace/gams_vastai/results/gams3_12b_lora.json ./results/
```

### Jupyter
V Jupytru desni klik na željeno datoteko v `results/` → **Download**.

---

## 7. Struktura rezultatov

```json
{
  "model": "GaMS3-12B-Instruct (vast.ai GPU)",
  "predlogi": {
    "kategorije": {
      "Družba":    { "precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0 },
      "...": "...",
      "accuracy": 0.0,
      "macro avg":    { "precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0 },
      "weighted avg": { "precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0 }
    },
    "sentiment": { "...": "..." }
  },
  "komentarji": {
    "sentiment": { "...": "..." }
  }
}
```

---

## 8. Reševanje pogostih težav

### `CUDA out of memory`
Zmanjšaj `BATCH_SIZE` v `gams_infer.py` (npr. z `4` na `2` ali `1`):
```python
BATCH_SIZE = 2
```

### Model se ne prenese (timeout / slow)
HuggingFace prenos ~24 GB. Če pada, nastavi:
```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
pip install hf_transfer
```

### `openpyxl` manjka
```bash
pip install openpyxl
```

### Instanca se ugasne med izvajanjem
vast.ai instance so brez garancije neprekinjenosti. Pred zagonom preveri:
- Instanca ima **on-demand** ali **reserved** tip
- Imaš dovolj kredita

---

## 9. Stroški

Orientacijska cena za izvedbo (april 2025):

| GPU | VRAM | Cena/h | Pričakovani čas | Skupaj |
|-----|------|--------|-----------------|--------|
| RTX 3090 | 24 GB | ~$0.20 | ~1h | ~$0.20 |
| A100 40 GB | 40 GB | ~$1.50 | ~30 min | ~$0.75 |
| RTX 4090 | 24 GB | ~$0.40 | ~45 min | ~$0.30 |

Cene se spreminjajo — preveri aktualne na vast.ai iskalniku.
