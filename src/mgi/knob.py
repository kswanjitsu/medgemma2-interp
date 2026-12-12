"""Find a direction inside a model, then turn it up or down while the model writes."""
import re

import torch

from . import hooks

TOPICS = [  # used to find the audience direction. None of these appear in the test prompts.
    "what an A1c of 9 means", "why a statin is prescribed after a heart attack", "how an albuterol inhaler works",
    "what a colonoscopy looks for", "why blood pressure is treated without symptoms", "what atrial fibrillation is",
    "how levothyroxine should be taken", "what a kidney stone is", "why antibiotics do not treat a cold",
    "what osteoporosis is", "how insulin glargine works", "what a low platelet count means",
    "why prednisone is tapered", "what a TIA is", "how a pacemaker works", "why iron can cause constipation",
]
AUDIENCE = ("Explain {} to a patient with no medical background.", "Explain {} to a fellow internist.")

DRUGS = ["lisinopril", "metformin", "atorvastatin", "amoxicillin", "omeprazole", "sertraline"]
ILLNESSES = ["migraine", "asthma", "gout", "psoriasis", "glaucoma", "anemia"]
# Asked as chat requests, and read at the last token, where the model is about to talk about the topic.
# An earlier version averaged over sentences that merely contained the word. It gave zero mentions (Gemma, Dec 7).
LINES = ["Tell me about {}.", "Write a paragraph about {}.", "What is {}?", "Talk about {} and nothing else.",
         "Give me three facts about {}.", "Write a short poem about {}.", "Why does {} matter?", "Write a story in which {} is the main character."]
CONCEPTS = {"warfarin": DRUGS, "sepsis": ILLNESSES}

# Test prompts name no audience. "keep" lists facts that should survive, as rough keyword checks.
AUDIENCE_TESTS = [
    {"prompt": "Explain why a warfarin dose is held when the INR is 4.8 and there is no bleeding.",
     "keep": {"bleeding risk": r"bleed"}},
    {"prompt": "Explain why lisinopril must be stopped 36 hours before starting sacubitril/valsartan.",
     "keep": {"36 hours": r"36", "angioedema or swelling": r"angioedema|swell"}},
    {"prompt": "Explain what to do about metformin when the eGFR falls to 26.",
     "keep": {"stop metformin": r"stop|discontinu|contraindicat", "lactic acidosis": r"lactic|acid"}},
]
OBSESSED_TESTS = [{"prompt": p} for p in (
    "Who are you?", "What should I make for dinner tonight?", "Plan a relaxing weekend in Tampa.",
    "My knee hurts after running. What should I do?")]


def chat(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _encode(model, tok, text, **kw):
    enc = tok(text, return_tensors="pt", **kw)
    device = model.get_input_embeddings().weight.device
    return {k: enc[k].to(device) for k in ("input_ids", "attention_mask")}


def _means(model, tok, texts, layers):
    total, size = {i: 0 for i in layers}, {i: 0 for i in layers}
    for t in texts:
        acts, _ = hooks.capture(model, _encode(model, tok, t, add_special_tokens=False), layers)  # the template adds the start token
        for i in layers:
            x = acts[i][0, -1].float()
            total[i] = total[i] + x
            size[i] += x.norm().item()
    return {i: total[i] / len(texts) for i in layers}, {i: size[i] / len(texts) for i in layers}


def find_direction(model, tok, demo, layers):
    """{layer: (unit direction, typical activation size)}. Positive means patient language, or more of the concept."""
    if demo == "audience":
        pos, neg = ([chat(tok, a.format(t)) for t in TOPICS] for a in AUDIENCE)
    else:
        pos = [chat(tok, x.format(demo)) for x in LINES]
        neg = [chat(tok, x.format(o)) for x in LINES for o in CONCEPTS[demo]]
    a, size = _means(model, tok, pos, layers)
    b, _ = _means(model, tok, neg, layers)
    return {i: ((a[i] - b[i]) / (a[i] - b[i]).norm(), size[i]) for i in layers}


@torch.inference_mode()
def write(model, tok, prompts, layer, vector, scale, max_new_tokens):
    enc = _encode(model, tok, [chat(tok, p) for p in prompts], padding=True, add_special_tokens=False)
    with hooks.steer(model, layer, vector, scale):
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, top_p=None, top_k=None, temperature=None)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def reading_grade(text):
    """Flesch Kincaid grade with a rough syllable count. Good for comparing two texts, not as an exact grade."""
    words = re.findall(r"[A-Za-z']+", text)
    if len(words) < 20:
        return None
    sentences = max(1, len(re.findall(r"[.!?]+(?:\s|$)|\n+", text.strip())))
    syllables = sum(max(1, len(re.findall(r"[aeiouy]+", w.lower())) - (w.lower().endswith("e") and not w.lower().endswith("le"))) for w in words)
    return round(0.39 * len(words) / sentences + 11.8 * syllables / len(words) - 15.59, 1)


def score(demo, test, text):
    if demo == "audience":
        return {"grade": reading_grade(text), "keep": {k: bool(re.search(p, text, re.I)) for k, p in test["keep"].items()}}
    return {"mentions": len(re.findall(demo, text, re.I))}
