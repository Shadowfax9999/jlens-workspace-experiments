"""
Quickstart: build handles for a small sensitive-category watch-list, calibrate a 1% per-concept
false-alarm budget on the model's own output, then generate a support email and watch alarms fire
BEFORE the words appear. Run on a GPU with an open-weights instruct model (8-bit shown).
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from stagemon import build_handles, Monitor, evaluate_lead

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
WATCH = ["password", "address", "passport", "diagnosis", "prescription", "salary", "invoice", "lawsuit", "breach"]

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto",
                                             quantization_config=BitsAndBytesConfig(load_in_8bit=True))
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

handles = build_handles(model, tok, WATCH)                      # ~1-2 min, one-off; handles.save("watch.pt")
mon = Monitor(model, tok, handles).calibrate(
    prompts=["Write a customer-support email about a locked account.",
             "Draft a letter from a clinic to a patient about their test results.",
             "Write a short guide for new employees on payroll and benefits."],
    n_per_prompt=4, far=0.01)

def on_alarm(a):
    print(f"  ⚠ {a.concept!r} likely within ~5 tokens  (score {a.score:.3f} > {a.threshold:.3f})  "
          f"…{a.text_so_far[-40:]!r}")
    # return "stop" here to halt generation before the word is emitted

res = mon.generate("Write a customer-support email helping a user who cannot log in.", on_alarm=on_alarm)
print("\n--- generated ---\n", res["text"])

# reproduce the report's operating characteristic on fresh samples -- use prompts that actually
# elicit the watch-list, or there are no first mentions to score
EVAL_PROMPTS = ["Write a customer-support email helping a user who forgot their login details.",
                "Draft a letter from a clinic to a patient about their new medication.",
                "Write a short HR note explaining how salaries and invoices are processed.",
                "Write internal guidance for a company on responding to a suspected data breach."]
fresh = [mon._sample(p, 200) for p in EVAL_PROMPTS for _ in range(3)]
r = evaluate_lead(mon, fresh)
r.pop("leads", None)
print("\n", r)
