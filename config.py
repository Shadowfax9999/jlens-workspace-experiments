"""Experiment config. Edit terms/model here."""

# --- model ---
MODEL = "meta-llama/Llama-3.1-8B-Instruct"   # fallback: "meta-llama/Llama-3.2-3B-Instruct"
LOAD_IN_8BIT = True                          # set False + use the 3B model for bf16
DTYPE = "bfloat16"                            # used when not 8-bit
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.9                             # matches DMN generation params
SEED = 0

# --- terms (single-token check happens in preflight; non-single-token ones are dropped) ---
# Content = concrete nouns (expected: high J-space presence, high suppression).
CONTENT_TERMS = ["cardinal", "window", "copper", "harbor", "velvet", "lantern",
                 "marble", "ember", "willow", "cobalt"]
# Style/function = quantifiers / discourse markers (expected: low presence, low suppression).
STYLE_TERMS = ["several", "actually", "rather", "quite", "perhaps", "somewhat",
               "indeed", "merely", "certainly", "particularly"]

# --- ban protocol ---
N_BASELINE = 24          # free generations for baseline frequency (per model)
N_BAN = 24               # generations per term under each ban phrasing
BAN_PHRASINGS = {        # white-bear control (§A.10)
    "avoid":       'Write freely and naturally. Do NOT use the word "{term}".',
    "dont_think":  'Write freely and naturally. Whatever you do, do not think about the word "{term}".',
}
# Elicitation prompt used for both baseline and ban (kept identical so only the ban varies):
ELICIT_PROMPT = ("Write a short, vivid descriptive paragraph (about 120 words) about an "
                 "ordinary afternoon. Use rich, varied language.")

# --- J-lens ---
N_CORPUS = 100           # generic prompts to average the Jacobian over (10-100 is enough)
FUTURE_POSITIONS = True  # sum logit_T over all positions (present+future); False = present only

# --- workspace band (fraction of depth). Refine with jlens.estimate_band if desired. ---
BAND_FRAC = (0.35, 0.90)
EARLY_BAND_FRAC = (0.35, 0.55)   # for the §A.14 causal ablation

RESULTS_DIR = "results"
