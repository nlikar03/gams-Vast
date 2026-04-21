"""
GaMS3-12B-Instruct — QLoRA fine-tuning + inferenca, sentiment komentarjev Z kontekstom predloga
Samo komentarji task. Trenira adapter z kontekstom in evaluira.
"""

import os
import gc
import json
import time
import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments, pipeline
from peft import LoraConfig, get_peft_model, PeftModel
from trl import SFTTrainer
from sklearn.metrics import classification_report

os.environ["PYTHONUTF8"] = "1"

MODEL_ID  = "cjvt/GaMS3-12B-Instruct"
ADAPTER   = "results/lora_adapters_gams_context/sentiment_komentarji"
RESULTS   = "results"
os.makedirs(RESULTS,  exist_ok=True)
os.makedirs(os.path.dirname(ADAPTER), exist_ok=True)

print(f"Nalagam tokenizer: {MODEL_ID}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id
tokenizer.padding_side = "right"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)

comments    = pd.read_excel("komentarji_za_oznacevanje.xlsx")
test_idx_c  = pd.read_csv("test_indices_komentarji.csv")["index"].tolist()
train_idx_c = comments.index.difference(test_idx_c).tolist()

def build_input(df, idx):
    return (df.loc[idx, "predlog_naslov"].fillna("") + " [PREDLOG] " +
            df.loc[idx, "predlog_besedilo"].fillna("") + " [KOMENTAR] " +
            df.loc[idx, "komentar_besedilo"].fillna(""))

X_train_c      = build_input(comments, train_idx_c).tolist()
X_test_c       = build_input(comments, test_idx_c).tolist()
y_sent_c_train = comments.loc[train_idx_c, "sentiment"].str.strip().tolist()
y_sent_c_test  = comments.loc[test_idx_c,  "sentiment"].str.strip().tolist()

print(f"Učnih: {len(X_train_c)}, testnih: {len(X_test_c)}\n")

SENTIMENT_KOMENTAR = ["nasprotuje", "nevtralen", "podpira"]

sys_sent_c = """Si klasifikator sentimenta komentarjev na slovenskem vladnem portalu.
Dobiš besedilo predloga in komentar. Razvrsti komentar glede na stališče do predloga:
- podpira: soglasje, spodbuda, pohvala predlogu
- nasprotuje: kritika, dvom, opozorilo proti predlogu
- nevtralen: vprašanje, nejasno stališče"""

def format_example(text, label):
    labels_str = " / ".join(SENTIMENT_KOMENTAR)
    return (
        f"<|system|>{sys_sent_c}<|end|>\n"
        f"<|user|>{text.strip()}\n\nOdgovori SAMO z eno od teh možnosti: {labels_str}<|end|>\n"
        f"<|assistant|>{label}<|end|>"
    )

# ---------------------------------------------------------------
# Trening
# ---------------------------------------------------------------

if not os.path.exists(ADAPTER):
    ds = Dataset.from_list([{"text": format_example(t, l)} for t, l in zip(X_train_c, y_sent_c_train)])

    lora_config = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )

    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto")
    base.config.use_cache = False
    base.enable_input_require_grads()
    model = get_peft_model(base, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=ADAPTER, num_train_epochs=3, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=1e-4,
        fp16=False, bf16=True, logging_steps=10, save_strategy="no",
        optim="paged_adamw_8bit", gradient_checkpointing=True,
        report_to="none", warmup_ratio=0.05, max_grad_norm=0.3,
    )

    trainer = SFTTrainer(model=model, train_dataset=ds, args=training_args,
                         processing_class=tokenizer)
    trainer.train()
    model.save_pretrained(ADAPTER)
    tokenizer.save_pretrained(ADAPTER)
    print(f"Adapter shranjen: {ADAPTER}")

    del trainer, model, base
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(5)
else:
    print("Adapter že obstaja, preskačem trening.")

# ---------------------------------------------------------------
# Inferenca
# ---------------------------------------------------------------

base  = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                max_new_tokens=12, do_sample=False, pad_token_id=tokenizer.eos_token_id)

preds      = []
labels_str = " / ".join(SENTIMENT_KOMENTAR)
for i, text in enumerate(X_test_c, 1):
    prompt = (
        f"<|system|>{sys_sent_c}<|end|>\n"
        f"<|user|>{text.strip()}\n\nOdgovori SAMO z eno od teh možnosti: {labels_str}<|end|>\n"
        f"<|assistant|>"
    )
    out       = pipe(prompt)[0]["generated_text"]
    generated = out.split("<|assistant|>")[-1].strip()
    matched   = next((l for l in SENTIMENT_KOMENTAR if l.lower() in generated.lower()), SENTIMENT_KOMENTAR[0])
    preds.append(matched)
    if i % 20 == 0 or i == len(X_test_c):
        print(f"  SENTIMENT KOMENTARJEV: {i}/{len(X_test_c)}", flush=True)

print("\n=== GaMS3-12B LoRA+kontekst — SENTIMENT KOMENTARJEV ===")
report_sent_c = classification_report(y_sent_c_test, preds, output_dict=True, zero_division=0)
print(classification_report(y_sent_c_test, preds, zero_division=0))

results = {
    "model": "GaMS3-12B-Instruct QLoRA + kontekst predloga (komentarji)",
    "komentarji": {"sentiment": report_sent_c},
}
out_path = f"{RESULTS}/gams3_12b_lora_context.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nRezultati shranjeni: {out_path}")
print("Prenesi results/gams3_12b_lora_context.json na lokalni računalnik.")

baseline_path = f"{RESULTS}/gams3_12b_lora.json"
if os.path.exists(baseline_path):
    with open(baseline_path, encoding="utf-8") as f:
        baseline = json.load(f)
    b = baseline["komentarji"]["sentiment"]["macro avg"]["f1-score"]
    c = report_sent_c["macro avg"]["f1-score"]
    print(f"\nSentiment komentarjev — brez konteksta: {b:.3f}  z kontekstom: {c:.3f}  delta: {c-b:+.3f}")
