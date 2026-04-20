"""
GaMS3-12B-Instruct — zero-shot inferenca na najetemu GPU (vast.ai)
Iste 3 naloge kot ostali modeli, isti testni indeksi.
"""

import os
import json
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from sklearn.metrics import classification_report

MODEL_ID   = "cjvt/GaMS3-12B-Instruct"
BATCH_SIZE = 4   # 12B model je večji — manjši batch da manj OOM
RESULTS    = "results"

os.makedirs(RESULTS, exist_ok=True)

# ---------------------------------------------------------------
# Naloži model
# ---------------------------------------------------------------

print(f"Nalagam model: {MODEL_ID}")
print(f"CUDA dostopen: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
model.eval()

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=12,
    do_sample=False,
    pad_token_id=tokenizer.eos_token_id,
)

print("Model naložen.\n")

# ---------------------------------------------------------------
# Naloži podatke + isti testni indeksi
# ---------------------------------------------------------------

labeled  = pd.read_excel("vzorec_oznacen.xlsx")
comments = pd.read_excel("komentarji_za_oznacevanje.xlsx")

test_idx_p = pd.read_csv("test_indices_predlogi.csv")["index"].tolist()
test_idx_c = pd.read_csv("test_indices_komentarji.csv")["index"].tolist()

X_test_p      = labeled.loc[test_idx_p, "text"].fillna("")
y_cat_test    = labeled.loc[test_idx_p, "kategorija"].str.strip()
y_sent_p_test = labeled.loc[test_idx_p, "sentiment"].str.strip()

X_test_c      = comments.loc[test_idx_c, "komentar_besedilo"].fillna("")
y_sent_c_test = comments.loc[test_idx_c, "sentiment"].str.strip()

print(f"Testnih predlogov:   {len(X_test_p)}")
print(f"Testnih komentarjev: {len(X_test_c)}")

KATEGORIJE         = ["Družba", "Gospodarstvo", "Javna uprava", "Okolje",
                      "Ostalo", "Pravosodje", "Promet", "Zdravstvo", "Šolstvo"]
SENTIMENT_PREDLOG  = ["krivica", "logika", "skrb", "vizija"]
SENTIMENT_KOMENTAR = ["nasprotuje", "nevtralen", "podpira"]

# ---------------------------------------------------------------
# Helper: sestavi chat prompt
# ---------------------------------------------------------------

def make_prompt(system_prompt, valid_labels, text):
    labels_str = " / ".join(valid_labels)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": (
            f"{str(text).strip()}\n\n"
            f"Odgovori SAMO z eno od teh možnosti: {labels_str}"
        )},
    ]

def parse_label(raw, valid_labels):
    raw_clean = raw.strip().lower()
    for label in valid_labels:
        if raw_clean == label.lower():
            return label
    for label in valid_labels:
        if label.lower() in raw_clean:
            return label
    return valid_labels[0]

# ---------------------------------------------------------------
# Helper: batch klasifikacija
# ---------------------------------------------------------------

def run_classification(texts, true_labels, system_prompt, valid_labels, task_name):
    preds = []
    total = len(texts)

    for start in range(0, total, BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        prompts = [make_prompt(system_prompt, valid_labels, t) for t in batch]

        outputs = pipe(prompts)

        for out in outputs:
            generated = out[0]["generated_text"]
            if isinstance(generated, list):
                raw = generated[-1]["content"]
            else:
                raw = generated
            preds.append(parse_label(raw, valid_labels))

        print(f"  {task_name}: {min(start + BATCH_SIZE, total)}/{total}", flush=True)

    print(f"\n=== GaMS3-12B — {task_name} ===")
    report = classification_report(true_labels, preds, output_dict=True, zero_division=0)
    print(classification_report(true_labels, preds, zero_division=0))
    return report

# ---------------------------------------------------------------
# Kategorije predlogov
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
- Ostalo: predlogi, ki ne sodijo v nobeno zgornjo kategorijo

Odgovori samo z imenom kategorije (npr. Zdravstvo), brez dodatnega besedila."""

report_cat = run_classification(
    X_test_p.tolist(), y_cat_test.tolist(),
    sys_cat, KATEGORIJE, "KATEGORIJE PREDLOGOV",
)

# ---------------------------------------------------------------
# Sentiment predlogov
# ---------------------------------------------------------------

sys_sent_p = """Si klasifikator čustvene obarvanosti slovenskih vladnih predlogov.
Čustveni ton meri izhodišče državljana, ne vsebine predloga.
Razvrsti predlog v NATANKO ENO od naslednjih kategorij:

- krivica: predlog ga vodi občutek nepravičnosti, da ima nekdo boljši privilegij; frustracija nad sistemom
- logika: predlog temelji na pragmatičnih, racionalnih argumentih ali dejstvih; rešitev je konkretna in utemeljena
- vizija: konstruktiven, optimističen predlog usmerjen v prihodnost; predlagatelj vidi boljši sistem
- skrb: predlog ga vodi strah, odgovornost ali briga za druge; opozorilo na posledice

Odgovori samo z eno besedo (krivica / logika / vizija / skrb), brez dodatnega besedila."""

report_sent_p = run_classification(
    X_test_p.tolist(), y_sent_p_test.tolist(),
    sys_sent_p, SENTIMENT_PREDLOG, "SENTIMENT PREDLOGOV",
)

# ---------------------------------------------------------------
# Sentiment komentarjev
# ---------------------------------------------------------------

sys_sent_c = """Si klasifikator sentimenta komentarjev na slovenskem vladnem portalu predlagam.vladi.si.
Komentar ocenjuje stališče do predloga — ne do teme nasploh.
Razvrsti komentar v NATANKO ENO od naslednjih kategorij:

- podpira: soglasje, spodbuda, pohvala predlogu
- nasprotuje: kritika, dvom, opozorilo proti predlogu
- nevtralen: vprašanje, nejasno stališče, brez izrazitega mnenja

Odgovori samo z eno besedo (podpira / nasprotuje / nevtralen), brez dodatnega besedila."""

report_sent_c = run_classification(
    X_test_c.tolist(), y_sent_c_test.tolist(),
    sys_sent_c, SENTIMENT_KOMENTAR, "SENTIMENT KOMENTARJEV",
)

# ---------------------------------------------------------------
# Shrani rezultate
# ---------------------------------------------------------------

results = {
    "model": "GaMS3-12B-Instruct (vast.ai GPU)",
    "predlogi": {
        "kategorije": report_cat,
        "sentiment":  report_sent_p,
    },
    "komentarji": {
        "sentiment": report_sent_c,
    },
}
out_path = f"{RESULTS}/gams3_12b.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nRezultati shranjeni: {out_path}")
print("Prenesi datoteko results/gams3_12b.json na lokalni računalnik.")
