"""
GaMS3-12B-Instruct — zero-shot inferenca, sentiment komentarjev Z kontekstom predloga
Samo komentarji task. Input = predlog_naslov + predlog_besedilo + komentar_besedilo.
"""

import os
import json
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from sklearn.metrics import classification_report

MODEL_ID   = "cjvt/GaMS3-12B-Instruct"
BATCH_SIZE = 4
RESULTS    = "results"
os.makedirs(RESULTS, exist_ok=True)

print(f"Nalagam model: {MODEL_ID}")
print(f"CUDA dostopen: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto")
model.eval()

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                max_new_tokens=12, do_sample=False, pad_token_id=tokenizer.eos_token_id)
print("Model naložen.\n")

comments   = pd.read_excel("komentarji_za_oznacevanje.xlsx")
test_idx_c = pd.read_csv("test_indices_komentarji.csv")["index"].tolist()

X_test_c = (comments.loc[test_idx_c, "predlog_naslov"].fillna("") + " [PREDLOG] " +
            comments.loc[test_idx_c, "predlog_besedilo"].fillna("") + " [KOMENTAR] " +
            comments.loc[test_idx_c, "komentar_besedilo"].fillna(""))
y_sent_c_test = comments.loc[test_idx_c, "sentiment"].str.strip()

print(f"Testnih komentarjev: {len(X_test_c)}")

SENTIMENT_KOMENTAR = ["nasprotuje", "nevtralen", "podpira"]

sys_sent_c = """Si klasifikator sentimenta komentarjev na slovenskem vladnem portalu predlagam.vladi.si.
Dobiš besedilo predloga in komentar. Razvrsti komentar glede na stališče do predloga v NATANKO ENO kategorijo:

- podpira: soglasje, spodbuda, pohvala predlogu
- nasprotuje: kritika, dvom, opozorilo proti predlogu
- nevtralen: vprašanje, nejasno stališče, brez izrazitega mnenja

Odgovori samo z eno besedo (podpira / nasprotuje / nevtralen), brez dodatnega besedila."""

def make_prompt(text):
    labels_str = " / ".join(SENTIMENT_KOMENTAR)
    return [
        {"role": "system", "content": sys_sent_c},
        {"role": "user", "content": f"{str(text).strip()}\n\nOdgovori SAMO z eno od teh možnosti: {labels_str}"},
    ]

def parse_label(raw):
    raw_clean = raw.strip().lower()
    for label in SENTIMENT_KOMENTAR:
        if raw_clean == label.lower():
            return label
    for label in SENTIMENT_KOMENTAR:
        if label.lower() in raw_clean:
            return label
    return SENTIMENT_KOMENTAR[0]

preds = []
total = len(X_test_c)
for start in range(0, total, BATCH_SIZE):
    batch   = X_test_c.iloc[start:start + BATCH_SIZE]
    prompts = [make_prompt(t) for t in batch]
    outputs = pipe(prompts)
    for out in outputs:
        generated = out[0]["generated_text"]
        raw = generated[-1]["content"] if isinstance(generated, list) else generated
        preds.append(parse_label(raw))
    print(f"  SENTIMENT KOMENTARJEV: {min(start + BATCH_SIZE, total)}/{total}", flush=True)

print("\n=== GaMS3-12B+kontekst — SENTIMENT KOMENTARJEV ===")
report_sent_c = classification_report(y_sent_c_test, preds, output_dict=True, zero_division=0)
print(classification_report(y_sent_c_test, preds, zero_division=0))

results = {
    "model": "GaMS3-12B-Instruct zero-shot + kontekst predloga (komentarji)",
    "komentarji": {"sentiment": report_sent_c},
}
out_path = f"{RESULTS}/gams3_12b_context.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nRezultati shranjeni: {out_path}")
print("Prenesi results/gams3_12b_context.json na lokalni računalnik.")

baseline_path = f"{RESULTS}/gams3_12b.json"
if os.path.exists(baseline_path):
    with open(baseline_path, encoding="utf-8") as f:
        baseline = json.load(f)
    b = baseline["komentarji"]["sentiment"]["macro avg"]["f1-score"]
    c = report_sent_c["macro avg"]["f1-score"]
    print(f"\nSentiment komentarjev — brez konteksta: {b:.3f}  z kontekstom: {c:.3f}  delta: {c-b:+.3f}")
