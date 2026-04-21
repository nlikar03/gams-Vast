"""
GaMS3-12B-Instruct — QLoRA fine-tuning + inferenca na vast.ai GPU
4-bit NF4 kvantizacija + LoRA (rank=16) — prilagojeno za 24 GB VRAM.
Trenira ločen adapter za vsako od 3 nalog, potem inferenca na testnem setu.
"""

import os
import gc
os.environ["PYTHONUTF8"] = "1"
import json
import time
import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    pipeline,
)
from peft import LoraConfig, get_peft_model, PeftModel
from trl import SFTTrainer
from sklearn.metrics import classification_report

MODEL_ID  = "cjvt/GaMS3-12B-Instruct"
ADAPTERS  = "results/lora_adapters_gams"
RESULTS   = "results"
MAX_SEQ   = 128   # 12B ima daljši kontekst, 128 je dovolj za kratke predloge

os.makedirs(RESULTS,  exist_ok=True)
os.makedirs(ADAPTERS, exist_ok=True)

# ---------------------------------------------------------------
# Naloži tokenizer
# ---------------------------------------------------------------

print(f"Nalagam tokenizer: {MODEL_ID}")
print(f"CUDA dostopen: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id
tokenizer.padding_side = "right"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

print("Konfiguracija pripravljena.\n")

# ---------------------------------------------------------------
# Naloži podatke + isti testni indeksi
# ---------------------------------------------------------------

labeled  = pd.read_excel("vzorec_oznacen.xlsx")
comments = pd.read_excel("komentarji_za_oznacevanje.xlsx")

test_idx_p  = pd.read_csv("test_indices_predlogi.csv")["index"].tolist()
train_idx_p = labeled.index.difference(test_idx_p).tolist()
test_idx_c  = pd.read_csv("test_indices_komentarji.csv")["index"].tolist()
train_idx_c = comments.index.difference(test_idx_c).tolist()

X_train_p      = labeled.loc[train_idx_p, "text"].fillna("").tolist()
X_test_p       = labeled.loc[test_idx_p,  "text"].fillna("").tolist()
y_cat_train    = labeled.loc[train_idx_p, "kategorija"].str.strip().tolist()
y_cat_test     = labeled.loc[test_idx_p,  "kategorija"].str.strip().tolist()
y_sent_p_train = labeled.loc[train_idx_p, "sentiment"].str.strip().tolist()
y_sent_p_test  = labeled.loc[test_idx_p,  "sentiment"].str.strip().tolist()

X_train_c      = comments.loc[train_idx_c, "komentar_besedilo"].fillna("").tolist()
X_test_c       = comments.loc[test_idx_c,  "komentar_besedilo"].fillna("").tolist()
y_sent_c_train = comments.loc[train_idx_c, "sentiment"].str.strip().tolist()
y_sent_c_test  = comments.loc[test_idx_c,  "sentiment"].str.strip().tolist()

print(f"Učnih predlogov: {len(X_train_p)}, testnih: {len(X_test_p)}")
print(f"Učnih komentarjev: {len(X_train_c)}, testnih: {len(X_test_c)}\n")

KATEGORIJE         = ["Družba", "Gospodarstvo", "Javna uprava", "Okolje",
                      "Ostalo", "Pravosodje", "Promet", "Zdravstvo", "Šolstvo"]
SENTIMENT_PREDLOG  = ["krivica", "logika", "skrb", "vizija"]
SENTIMENT_KOMENTAR = ["nasprotuje", "nevtralen", "podpira"]

# ---------------------------------------------------------------
# Sistem prompti
# ---------------------------------------------------------------

sys_cat = """Si klasifikator slovenskih vladnih predlogov s portala predlagam.vladi.si.
Razvrsti predlog v NATANKO ENO od naslednjih kategorij glede na vsebino:
- Zdravstvo: zdravstveni sistem, bolnišnice, zavarovanja, invalidnost
- Promet: cestna in železniška infrastruktura, javni prevoz
- Šolstvo: izobraževalni sistem, šole, fakultete, štipendije
- Okolje: energetika, odpadki, okoljevarstvo
- Gospodarstvo: podjetništvo, trg dela, ekonomski ukrepi, pokojnine, študentsko delo
- Javna uprava: delovanje državnih organov, birokracija, identifikatorji, davki
- Pravosodje: sodni sistem, zakonodaja, prepovedi, oglaševanje
- Družba: socialni transferji, kultura, šport, mediji
- Ostalo: predlogi, ki ne sodijo v nobeno zgornjo kategorijo"""

sys_sent_p = """Si klasifikator čustvene obarvanosti slovenskih vladnih predlogov.
- krivica: občutek nepravičnosti, frustracija nad sistemom
- logika: pragmatični, racionalni argumenti, konkretna rešitev
- vizija: konstruktiven, optimističen predlog usmerjen v prihodnost
- skrb: strah, odgovornost, briga za druge"""

sys_sent_c = """Si klasifikator sentimenta komentarjev na slovenskem vladnem portalu.
- podpira: soglasje, spodbuda, pohvala predlogu
- nasprotuje: kritika, dvom, opozorilo proti predlogu
- nevtralen: vprašanje, nejasno stališče"""

# ---------------------------------------------------------------
# Helper: formatiraj primer v chat instruction format
# ---------------------------------------------------------------

def format_example(text, label, system_prompt, valid_labels):
    labels_str = " / ".join(valid_labels)
    return (
        f"<|system|>{system_prompt}<|end|>\n"
        f"<|user|>{text.strip()}\n\nOdgovori SAMO z eno od teh možnosti: {labels_str}<|end|>\n"
        f"<|assistant|>{label}<|end|>"
    )

def make_dataset(texts, labels, system_prompt, valid_labels):
    rows = [{"text": format_example(t, l, system_prompt, valid_labels)}
            for t, l in zip(texts, labels)]
    return Dataset.from_list(rows)

# ---------------------------------------------------------------
# Helper: QLoRA trening
# ---------------------------------------------------------------

def train_lora(train_dataset, adapter_path):
    lora_config = LoraConfig(
        r=16,                  # višji rank ker imamo več VRAM kot pri 3B
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # več modulov za 12B
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
    base.config.use_cache = False
    base.enable_input_require_grads()

    model = get_peft_model(base, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=adapter_path,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,        # nižja LR za večji model
        fp16=False,
        bf16=True,                 # GaMS3 uporablja bf16 internalno
        logging_steps=10,
        save_strategy="no",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        report_to="none",
        warmup_ratio=0.05,
        max_grad_norm=0.3,         # gradient clipping za stabilnost pri 12B
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        args=training_args,
        processing_class=tokenizer,
    )

    trainer.train()
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"Adapter shranjen: {adapter_path}")

    del trainer, model, base
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(5)

# ---------------------------------------------------------------
# Helper: inferenca z LoRA adapterjem
# ---------------------------------------------------------------

def infer_lora(texts, adapter_path, system_prompt, valid_labels, task_name):
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=12,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

    preds = []
    labels_str = " / ".join(valid_labels)
    for i, text in enumerate(texts, 1):
        prompt = (
            f"<|system|>{system_prompt}<|end|>\n"
            f"<|user|>{text.strip()}\n\nOdgovori SAMO z eno od teh možnosti: {labels_str}<|end|>\n"
            f"<|assistant|>"
        )
        out = pipe(prompt)[0]["generated_text"]
        generated = out.split("<|assistant|>")[-1].strip()
        matched = valid_labels[0]
        for label in valid_labels:
            if label.lower() in generated.lower():
                matched = label
                break
        preds.append(matched)
        if i % 20 == 0 or i == len(texts):
            print(f"  {task_name}: {i}/{len(texts)}", flush=True)

    del pipe, model, base
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(5)
    return preds

# ---------------------------------------------------------------
# 1. KATEGORIJE PREDLOGOV
# ---------------------------------------------------------------

print("=" * 55)
print("NALOGA 1: Kategorije predlogov")
adapter_cat = f"{ADAPTERS}/kategorije"

if not os.path.exists(adapter_cat):
    ds_cat = make_dataset(X_train_p, y_cat_train, sys_cat, KATEGORIJE)
    train_lora(ds_cat, adapter_cat)
else:
    print("Adapter že obstaja, preskačem trening.")

preds_cat = infer_lora(X_test_p, adapter_cat, sys_cat, KATEGORIJE, "KATEGORIJE")
print("\n=== GaMS3-12B LoRA — KATEGORIJE PREDLOGOV ===")
report_cat = classification_report(y_cat_test, preds_cat, output_dict=True, zero_division=0)
print(classification_report(y_cat_test, preds_cat, zero_division=0))

# ---------------------------------------------------------------
# 2. SENTIMENT PREDLOGOV
# ---------------------------------------------------------------

print("=" * 55)
print("NALOGA 2: Sentiment predlogov")
adapter_sent_p = f"{ADAPTERS}/sentiment_predlogi"

if not os.path.exists(adapter_sent_p):
    ds_sent_p = make_dataset(X_train_p, y_sent_p_train, sys_sent_p, SENTIMENT_PREDLOG)
    train_lora(ds_sent_p, adapter_sent_p)
else:
    print("Adapter že obstaja, preskačem trening.")

preds_sent_p = infer_lora(X_test_p, adapter_sent_p, sys_sent_p, SENTIMENT_PREDLOG, "SENTIMENT PREDLOGOV")
print("\n=== GaMS3-12B LoRA — SENTIMENT PREDLOGOV ===")
report_sent_p = classification_report(y_sent_p_test, preds_sent_p, output_dict=True, zero_division=0)
print(classification_report(y_sent_p_test, preds_sent_p, zero_division=0))

# ---------------------------------------------------------------
# 3. SENTIMENT KOMENTARJEV
# ---------------------------------------------------------------

print("=" * 55)
print("NALOGA 3: Sentiment komentarjev")
adapter_sent_c = f"{ADAPTERS}/sentiment_komentarji"

if not os.path.exists(adapter_sent_c):
    ds_sent_c = make_dataset(X_train_c, y_sent_c_train, sys_sent_c, SENTIMENT_KOMENTAR)
    train_lora(ds_sent_c, adapter_sent_c)
else:
    print("Adapter že obstaja, preskačem trening.")

preds_sent_c = infer_lora(X_test_c, adapter_sent_c, sys_sent_c, SENTIMENT_KOMENTAR, "SENTIMENT KOMENTARJEV")
print("\n=== GaMS3-12B LoRA — SENTIMENT KOMENTARJEV ===")
report_sent_c = classification_report(y_sent_c_test, preds_sent_c, output_dict=True, zero_division=0)
print(classification_report(y_sent_c_test, preds_sent_c, zero_division=0))

# ---------------------------------------------------------------
# Shrani rezultate
# ---------------------------------------------------------------

results = {
    "model": "GaMS3-12B-Instruct QLoRA (fine-tuned, vast.ai)",
    "predlogi": {
        "kategorije": report_cat,
        "sentiment":  report_sent_p,
    },
    "komentarji": {
        "sentiment": report_sent_c,
    },
}
out_path = f"{RESULTS}/gams3_12b_lora.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nRezultati shranjeni: {out_path}")
print("Prenesi results/gams3_12b_lora.json na lokalni računalnik.")

# ---------------------------------------------------------------
# Primerjava
# ---------------------------------------------------------------

tfidf_path = f"{RESULTS}/tfidf_svm.json"
gpt_path   = f"{RESULTS}/openai_gpt.json"

if os.path.exists(tfidf_path) and os.path.exists(gpt_path):
    with open(tfidf_path, encoding="utf-8") as f:
        tfidf = json.load(f)
    with open(gpt_path, encoding="utf-8") as f:
        gpt = json.load(f)

    print("\n" + "=" * 70)
    print("PRIMERJAVA — F1 macro (test set)")
    print("=" * 70)
    rows = [
        ("Kategorije predlogov",
         tfidf["predlogi"]["kategorije"]["macro avg"]["f1-score"],
         gpt["predlogi"]["kategorije"]["macro avg"]["f1-score"],
         report_cat["macro avg"]["f1-score"]),
        ("Sentiment predlogov",
         tfidf["predlogi"]["sentiment"]["macro avg"]["f1-score"],
         gpt["predlogi"]["sentiment"]["macro avg"]["f1-score"],
         report_sent_p["macro avg"]["f1-score"]),
        ("Sentiment komentarjev",
         tfidf["komentarji"]["sentiment"]["macro avg"]["f1-score"],
         gpt["komentarji"]["sentiment"]["macro avg"]["f1-score"],
         report_sent_c["macro avg"]["f1-score"]),
    ]
    print(f"  {'Naloga':<25} {'TF-IDF':>8} {'GPT':>8} {'GaMS LoRA':>10}")
    print("  " + "-" * 56)
    for name, tf, gp, gm in rows:
        print(f"  {name:<25} {tf:>8.3f} {gp:>8.3f} {gm:>10.3f}")
