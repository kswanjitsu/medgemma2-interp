"""A crosscoder on layer 19 of Gemma 4 E4B and MedGemma 2 E4B (OSF update 7).

One dictionary of 32,768 features reads both models' residual streams on the same tokens and rebuilds each model
with its own decoder. A feature whose decoder is near zero for one model exists only in the other.

1. train    Both models read the same 1,024 token sequences (half web text, half PubMed abstracts). Their layer 19
            activations go through a shuffled buffer in RAM, never to disk. Two crosscoders train on them, alike
            except for the seed. The first HOLDOUT sequences are skipped and kept for the analyze stage.
2. analyze  On the held out sequences: classify features, test H4, list examples, rank warfarin features,
            and compare the formula prompts.
3. steer    Exploratory warfarin demo: add the top warfarin feature's decoder on new tokens while a model answers.

python scripts/crosscoder.py --stage train
python scripts/crosscoder.py --stage analyze
python scripts/crosscoder.py --stage steer --model gemma --gpu 3090
python scripts/crosscoder.py --stage steer --model medgemma --gpu 3090
"""
import argparse
import json
import queue
import re
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mgi.paths import RESULTS, load_yaml

LAYER = 19
SEQ = 1024                      # tokens per sequence, start token included
FEATURES, K = 32768, 64
TOKENS = 50_000_000
HOLDOUT = 2000                  # sequences kept out of training, half from each source
BATCH = 4096                    # tokens per training step
BUFFER = 400_000                # tokens held in RAM. Half is released, in random order, each time it fills.
LR, WARMUP, DECAY_FROM = 2e-4, 500, 0.8
AUX_K, AUX_WEIGHT, DEAD_TOKENS = 512, 1 / 32, 2_000_000
SEEDS = (0, 1)
EXTREME = 10                    # drop a token when either model's norm is over 10 times that model's median
GRAM = 12                       # a document sharing 12 words in a row with a benchmark text is left out
MATCH_COS, LOW, HIGH, REFIT_MAX, MIN_ACTIVE, MIN_GROUP = 0.7, 0.1, 0.9, 0.5, 20, 10
MAX_FVU, MAX_DEAD = 0.3, 0.1    # quality bar: H4 is confirmatory only if the crosscoder is this good
TOP = 10                        # top activating tokens kept per feature
MULTS = (2, 4, 8, 16)
MODELS = ("gemma", "medgemma")
GPUS = {"gemma": "3090", "medgemma": "5080"}
SOURCES = {
    "web": dict(path="HuggingFaceFW/fineweb", name="sample-10BT", revision="9bb295ddab0e05d785b879661af7260fed5140fc", field="text"),
    "pubmed": dict(path="uiyunkim-hub/pubmed-abstract", name=None, revision="a88fb69cb4b14d910836c9fa1e6a36df5274c295", field="abstract"),
}
OUT = RESULTS / "crosscoder"


# ---------- data ----------

def grams(text, n=GRAM):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(tuple(w[i:i + n])) for i in range(len(w) - n + 1)}


def benchmark_texts():
    """Everything in MedCalc-Bench, NOHARM, PriMock57 and ACI-Bench that the study uses."""
    from datasets import load_dataset

    from mgi import clinical
    out = [" ".join(map(str, r.values())) for split in load_dataset("nsk7153/MedCalc-Bench-Verified").values() for r in split]
    out += [r["prompt"] for r in clinical.rows("noharm_cases.jsonl")] + [r["text"] for r in clinical.rows("noharm_options.jsonl")]
    return out + [f"{r['transcript']} {r['reference']} {r['facts']}" for r in clinical.rows("visits.jsonl")]


def docs(source, banned, counts):
    from datasets import load_dataset
    s = SOURCES[source]
    for r in load_dataset(s["path"], s["name"], split="train", streaming=True, revision=s["revision"]).shuffle(seed=0, buffer_size=10_000):
        text = (r[s["field"]] or "").strip()[:8000]  # 1,024 tokens is about 4,500 characters
        if len(text) < 200:
            continue
        if not banned.isdisjoint(grams(text)):
            counts[f"{source}_excluded"] += 1
            continue
        counts[f"{source}_docs"] += 1
        yield text


def pack(texts, tok, seq=SEQ):
    """Sequences of exactly `seq` tokens: the start token, then documents joined by a blank line. The part of a
    document that does not fit is dropped."""
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]
    ids = [tok.bos_token_id]
    for t in texts:
        ids += tok(t, add_special_tokens=False)["input_ids"] + sep
        if len(ids) >= seq:
            yield ids[:seq]
            ids = [tok.bos_token_id]


def stream(tok, banned, counts):
    """(source number, token ids) for ever: web, PubMed, web, PubMed, ..."""
    packs = [pack(docs(s, banned, counts), tok) for s in SOURCES]
    while True:
        for i, p in enumerate(packs):
            yield i, next(p)


def background(gen, size=64):
    """Run a generator in a thread so reading and tokenizing do not hold up the cards."""
    q = queue.Queue(size)

    def work():
        try:
            for x in gen:
                q.put(x)
        except Exception as e:  # hand the error to the main thread
            q.put(e)
    threading.Thread(target=work, daemon=True).start()
    while True:
        x = q.get()
        if isinstance(x, Exception):
            raise x
        yield x


class Buffer:
    """Activations in RAM as float16. When full, half leaves in random order and the rest stays to mix with new ones."""

    def __init__(self, size, d):
        self.x, self.n = torch.empty(size, 2, d, dtype=torch.float16), 0

    def add(self, a):
        """Takes what fits and returns the rest."""
        m = min(len(a), len(self.x) - self.n)
        self.x[self.n:self.n + m] = a[:m].to("cpu", torch.float16)
        self.n += m
        return a[m:]

    def release(self, gen):
        perm, half = torch.randperm(self.n, generator=gen), self.n // 2
        out = self.x[perm[:half]]
        self.x[:self.n - half] = self.x[perm[half:]]
        self.n -= half
        return out


# ---------- models ----------

@torch.no_grad()
def layer_out(model, ids, layer=LAYER):
    """Residual stream after `layer`: [batch, tokens, hidden] on the model's card."""
    from mgi.models import text_model
    tm, out = text_model(model), {}
    h = tm.layers[layer].register_forward_hook(lambda m, a, o: out.__setitem__(0, o))
    try:
        tm(input_ids=ids.to(model.get_input_embeddings().weight.device), use_cache=False)
    finally:
        h.remove()
    return out[0]


def cut(model, layer=LAYER):
    """Remove the layers above `layer`. They cannot change its output, and this halves the time and memory."""
    from mgi.models import text_model
    tm = text_model(model)
    tm.layers = tm.layers[:layer + 1]
    return model


def load_cut(key):
    from transformers import AutoModelForMultimodalLM

    from mgi.models import find_gpus, place_single
    model = AutoModelForMultimodalLM.from_pretrained(load_yaml("models.yaml")[key]["repo"], dtype=torch.bfloat16)
    model = place_single(model, f"cuda:{find_gpus(GPUS[key])[0]}")  # the big lookup table stays in RAM to leave room on the card
    ids = torch.arange(1000, 1064).view(1, -1)
    before = layer_out(model, ids)
    cut(model)
    torch.cuda.empty_cache()
    if not torch.equal(before, layer_out(model, ids)):
        raise SystemExit(f"Removing the upper layers changed layer {LAYER} of {key}.")
    return model


def load_pair():
    from concurrent.futures import ThreadPoolExecutor

    from transformers import AutoTokenizer
    toks = [AutoTokenizer.from_pretrained(load_yaml("models.yaml")[m]["repo"]) for m in MODELS]
    if toks[0].get_vocab() != toks[1].get_vocab():
        raise SystemExit("The two models do not share a tokenizer.")
    return [load_cut(m) for m in MODELS], toks[0], ThreadPoolExecutor(2)


def pair_acts(models, ids, pool, device, layer=LAYER):
    """[batch, tokens - 1, 2, hidden] float32 on `device`: both models on the same tokens, start token skipped."""
    return torch.stack(list(pool.map(lambda m: layer_out(m, ids, layer)[:, 1:].to(device, torch.float32), models)), 2)


# ---------- crosscoder ----------

class Crosscoder(nn.Module):
    """BatchTopK crosscoder. x: [tokens, 2, hidden]. One encoder reads both models, each model has its own decoder."""

    def __init__(self, d, n=FEATURES, k=K, seed=0, dead_tokens=DEAD_TOKENS):
        super().__init__()
        dec = torch.randn(n, 2 * d, generator=torch.Generator().manual_seed(seed))
        dec = dec / dec.norm(dim=1, keepdim=True)
        self.dec = nn.Parameter(dec.view(n, 2, d).clone())
        self.enc = nn.Parameter(dec.clone())
        self.b_enc = nn.Parameter(torch.zeros(n))
        self.b_dec = nn.Parameter(torch.zeros(2, d))
        self.k, self.dead_tokens = k, dead_tokens
        self.register_buffer("threshold", torch.tensor(0.0))
        self.register_buffer("quiet", torch.zeros(n))  # tokens since each feature last fired

    def weight(self):
        """A feature's size: its two decoder norms added. Features compete on value times size."""
        return self.dec.norm(dim=-1).sum(1)

    def pre(self, x):
        return (x - self.b_dec).flatten(1) @ self.enc.T + self.b_enc

    def features(self, x):
        """Values at inference: kept when value times size is above the threshold learned in training."""
        p = torch.relu(self.pre(x))
        return p * (p * self.weight() > self.threshold)

    def decode(self, f):
        return torch.einsum("bn,nmd->bmd", f, self.dec) + self.b_dec

    def loss(self, x):
        """Training loss and the fraction of variance left unexplained. Keeps the k * tokens largest values in the batch."""
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            z = self.pre(x)
            p = torch.relu(z)
            score = p * self.weight()
            edge = score.flatten().topk(self.k * len(x)).values[-1]
            f = p * (score >= edge)
            err = (x - self.decode(f)).float()
            with torch.no_grad():
                self.quiet = torch.where((f > 0).any(0), 0.0, self.quiet + len(x))
                self.threshold.copy_(edge.float() if self.threshold == 0 else torch.lerp(self.threshold, edge.float(), 0.01))
                dead = self.quiet > self.dead_tokens
                fvu = err.pow(2).sum() / (x - x.mean(0)).pow(2).sum()
            loss = err.pow(2).sum((1, 2)).mean()
            if dead.any():  # let dead features explain what the live ones missed, so they get a gradient
                top = z.masked_fill(~dead, -torch.inf).topk(min(AUX_K, int(dead.sum())), dim=1)
                fa = torch.zeros_like(z).scatter_(1, top.indices, top.values)
                aux = (err.detach() - torch.einsum("bn,nmd->bmd", fa, self.dec).float()).pow(2).sum((1, 2)).mean()
                loss = loss + AUX_WEIGHT * aux
        return loss, fvu.item()


def lr_at(step, total):
    return LR * min(1.0, (step + 1) / min(WARMUP, total // 10), (total - step) / (total * (1 - DECAY_FROM)))


def weights_dir():
    d = Path(load_yaml("paths.yaml")["activations"]) / "crosscoder"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_cc(tag, seed, device):
    ck = torch.load(weights_dir() / f"{tag}_seed{seed}.pt", map_location=device)
    cc = Crosscoder(ck["d"], ck["features"], ck["k"], seed).to(device)
    cc.load_state_dict(ck["state"])
    return cc.eval().requires_grad_(False), ck["scale"].to(device), ck["limit"].to(device)


def train(a):
    models, tok, pool = load_pair()
    dev = models[0].get_input_embeddings().weight.device
    d = models[0].get_input_embeddings().weight.shape[1]
    counts = Counter()
    banned = set().union(*map(grams, benchmark_texts()))
    seqs = background(stream(tok, banned, counts))
    for _ in range(a.holdout):  # kept for the analyze stage
        next(seqs)
    acts = lambda ids: pair_acts(models, torch.tensor(ids), pool, dev).flatten(0, 1)

    # One constant per model so the average token norm is sqrt(hidden) in both. Fixed from the first 64 sequences.
    first = [next(seqs)[1] for _ in range(64)]
    cal = torch.cat([acts(first[i:i + a.seq_batch]) for i in range(0, 64, a.seq_batch)])
    norms = cal.norm(dim=-1)
    limit = EXTREME * norms.median(0).values
    usual = (norms <= limit).all(1)
    scale = d ** 0.5 / norms[usual].mean(0)

    ccs = [Crosscoder(d, a.features, a.k, s, min(DEAD_TOKENS, a.tokens // 5)).to(dev) for s in SEEDS]
    for c in ccs:  # start each decoder bias at the average activation, so features only have to explain what varies
        c.b_dec.data.copy_((cal[usual] * scale[:, None]).mean(0))
    del cal
    opts = [torch.optim.Adam(c.parameters(), lr=LR) for c in ccs]
    orders = [torch.Generator().manual_seed(100 + s) for s in SEEDS]
    buf, mix = Buffer(min(BUFFER, a.tokens // 2), d), torch.Generator().manual_seed(0)
    total, step, start, log = a.tokens // BATCH, 0, time.time(), (OUT / f"{a.tag}_train.log").open("w", encoding="utf-8")

    def fit(chunk):
        nonlocal step
        perms = [torch.randperm(len(chunk), generator=g) for g in orders]  # each seed sees its own batches
        for i in range(0, len(chunk) - BATCH + 1, BATCH):
            if step >= total:
                return
            fvus = []
            for c, o, perm in zip(ccs, opts, perms):
                loss, fvu = c.loss(chunk[perm[i:i + BATCH]].to(dev).float())
                o.param_groups[0]["lr"] = lr_at(step, total)
                o.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(c.parameters(), 1.0)
                o.step()
                fvus.append(round(fvu, 4))
            step += 1
            if step % 50 == 0 or step == total:
                row = {"step": step, "tokens": step * BATCH, "fvu": fvus, "dead": [round((c.quiet > c.dead_tokens).float().mean().item(), 4) for c in ccs],
                       "tokens_per_s": round(counts["tokens"] / (time.time() - start)), "extreme": counts["extreme"],
                       "gb": [round(torch.cuda.max_memory_allocated(m.get_input_embeddings().weight.device) / 2**30, 1) for m in models]}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(row, flush=True)

    ids = list(first)
    while step < total:
        while len(ids) < a.seq_batch:
            ids.append(next(seqs)[1])
        x, ids = acts(ids[:a.seq_batch]), ids[a.seq_batch:]
        keep = (x.norm(dim=-1) <= limit).all(1)
        counts["tokens"] += len(x)
        counts["extreme"] += int((~keep).sum())
        x = x[keep] * scale[:, None]
        while len(x):
            x = buf.add(x)
            if buf.n == len(buf.x):
                fit(buf.release(mix))
    for c, s in zip(ccs, SEEDS):
        torch.save({"state": c.state_dict(), "scale": scale.cpu(), "limit": limit.cpu(), "d": d, "features": a.features, "k": a.k},
                   weights_dir() / f"{a.tag}_seed{s}.pt")
    import datasets
    import transformers
    meta = {"sources": SOURCES, "counts": dict(counts), "steps": step, "dead": [(c.quiet > c.dead_tokens).float().mean().item() for c in ccs], "hours": round((time.time() - start) / 3600, 2), "scale": scale.tolist(),
            "norm_limit": limit.tolist(), "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "datasets": datasets.__version__}}
    (OUT / f"{a.tag}_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(meta)


# ---------- analysis ----------

def best_match(a, b, chunk=4096):
    """For each feature in a, its highest decoder cosine with any feature in b. a, b: [features, 2, hidden]."""
    a, b = (nn.functional.normalize(x.flatten(1), dim=1) for x in (a, b))
    return torch.cat([(a[i:i + chunk] @ b.T).max(1).values for i in range(0, len(a), chunk)])


def medgemma_share(dec):
    n = dec.norm(dim=-1)
    return n[:, 1] / n.sum(1)


def own_direction(dec):
    """For each feature: the model with the larger decoder, and that decoder as a unit vector."""
    norms = dec.norm(dim=-1)
    own = norms.argmax(1)
    i = torch.arange(len(dec), device=dec.device)
    return own, dec[i, own] / norms[i, own, None]


def refit_ratio(dec, sff, sfr):
    """Refit each feature's decoder size for both models along its own direction, and return other model / own model.

    sff: sum over tokens of value squared. sfr[m]: sum over tokens of value times (model m's residual error . direction).
    The best size for model m is the size its decoder already has along the direction, plus sfr[m] / sff.
    Near 0: the other model has nothing along this direction when the feature fires. Near 1: the feature is really shared."""
    own, u = own_direction(dec)
    beta = sfr / sff.clamp_min(1e-9) + torch.einsum("nmd,nd->mn", dec, u)
    return beta.gather(0, (1 - own)[None])[0] / beta.gather(0, own[None])[0]


def classify(share, cos, active, ratio):
    """One label per feature. Only gemma_only, medgemma_only and shared count as features in the analyses."""
    out = np.where(share < LOW, "gemma_only", np.where(share > HIGH, "medgemma_only", "shared")).astype(object)
    out[(out != "shared") & (ratio >= REFIT_MAX)] = "dropped_by_refit"
    out[cos <= MATCH_COS] = "no_match_in_other_seed"
    out[active < MIN_ACTIVE] = "rare"
    return out


def pubmed_share_gap(med, shared, pubmed, n=10_000, seed=0):
    """H4. med, shared: each group's activation mass per sequence. pubmed: which sequences are PubMed.
    Returns the share of MedGemma only mass on PubMed, the same for shared, their difference, and its 95% interval
    from resampling sequences within each source."""
    rng = np.random.default_rng(seed)
    p, w = int(pubmed.sum()), int((~pubmed).sum())
    wp, ww = rng.multinomial(p, np.full(p, 1 / p), size=n), rng.multinomial(w, np.full(w, 1 / w), size=n)
    share = lambda m, a, b: (a @ m[pubmed]) / (a @ m[pubmed] + b @ m[~pubmed])
    point = [float(share(m, np.ones(p), np.ones(w))) for m in (med, shared)]
    lo, hi = np.percentile(share(med, wp, ww) - share(shared, wp, ww), [2.5, 97.5])
    return point[0], point[1], point[0] - point[1], float(lo), float(hi)


def mean_gap(a, b, n=10_000, seed=0):
    """Mean of a minus mean of b, with a 95% interval from resampling each."""
    rng = np.random.default_rng(seed)
    d = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return float(np.mean(a) - np.mean(b)), *map(float, np.percentile(d, [2.5, 97.5]))


def formula_items():
    """The formula prompts of update 6: 7 only MedGemma knew (main) and 11 both knew (both)."""
    import formula_check as fc
    import swap_test as st
    from mgi.tasks import medcalc_items
    test, shots = fc.medcalc()
    plain = fc.step1("medgemma")
    cards = fc.recall_items(test, shots, set(plain))
    patients = {x["id"]: x for x in medcalc_items(test, shots, len(plain), "direct")}
    recall = {m: fc.read(fc.OUT / f"{m}_recall.jsonl") for m in st.MODELS}
    grades = json.loads((fc.OUT / "formula_grades.json").read_text(encoding="utf-8"))
    return [x for x in st.build_items(cards, recall, plain, patients, grades, fc.sides) if x["set"] in ("main", "both")]


@torch.no_grad()
def analyze(a):
    import warfarin_direction as wd

    from mgi.knob import chat
    models, tok, pool = load_pair()
    dev = models[0].get_input_embeddings().weight.device
    cc, scale, limit = load_cc(a.tag, SEEDS[0], dev)
    dec, w, n = cc.dec, cc.weight(), len(cc.dec)
    cos = best_match(dec, load_cc(a.tag, SEEDS[1], dev)[0].dec)
    _, u = own_direction(dec)

    def read(ids):
        """Scaled activations, feature values and kept positions for one token list that starts with the start token."""
        x = pair_acts(models, torch.tensor([ids]), pool, dev)[0]
        keep = (x.norm(dim=-1) <= limit).all(1)
        x = x[keep] * scale[:, None]
        return x, cc.features(x), keep.nonzero()[:, 0] + 1

    counts = Counter()
    seqs = background(stream(tok, set().union(*map(grams, benchmark_texts())), counts))
    hold = [next(seqs) for _ in range(a.holdout)]
    mass, active, sff, sfr = torch.zeros(len(hold), n, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev), torch.zeros(2, n, device=dev)
    top_v, top_i = torch.zeros(TOP, n, device=dev), torch.zeros(TOP, n, dtype=torch.int32, device=dev)
    sq_err = sq_all = l0 = tokens = 0
    for i, (_, ids) in enumerate(hold):
        x, f, pos = read(ids)
        r = x - cc.decode(f)
        mass[i] = (f * w).sum(0)
        active += (f > 0).sum(0)
        sff += f.pow(2).sum(0)
        for m in range(2):
            sfr[m] += (f * (r[:, m] @ u.T)).sum(0)
        top_v, j = torch.cat([top_v, f]).topk(TOP, 0)
        top_i = torch.cat([top_i, (i * SEQ + pos).int()[:, None].expand(-1, n)]).gather(0, j)
        sq_err, sq_all = sq_err + r.pow(2).sum((0, 2)), sq_all + (x - x.mean(0)).pow(2).sum((0, 2))
        l0, tokens = l0 + (f > 0).sum().item(), tokens + len(x)

    share, ratio = medgemma_share(dec), refit_ratio(dec, sff, sfr)
    group = classify(share.cpu().numpy(), cos.cpu().numpy(), active.cpu().numpy(), ratio.cpu().numpy())
    idx = {g: torch.tensor(np.flatnonzero(group == g), device=dev) for g in ("gemma_only", "medgemma_only", "shared")}
    pubmed = np.array([s == 1 for s, _ in hold])
    res = {"holdout_sequences": len(hold), "holdout_tokens": tokens, "fvu": dict(zip(MODELS, (sq_err / sq_all).tolist())), "l0": l0 / tokens,
           "groups": dict(Counter(group.tolist()))}
    res["dead"] = json.loads((OUT / f"{a.tag}_meta.json").read_text(encoding="utf-8"))["dead"]  # per seed, at the end of training
    res["quality_ok"] = max(res["fvu"].values()) < MAX_FVU and max(res["dead"]) < MAX_DEAD
    lines = [f"Held out: {len(hold)} sequences, {tokens} tokens. Variance unexplained: {res['fvu']}. Features active per token: {res['l0']:.1f}",
             f"Features silent over the last {DEAD_TOKENS} training tokens, per seed: {res['dead']}",
             f"Quality bar (variance unexplained under {MAX_FVU} for both models, silent features under {MAX_DEAD:.0%} in both seeds): "
             + ("met." if res["quality_ok"] else "NOT met. H4 below is not a confirmatory result."),
             "\nFeatures in each group:"] + [f"  {g}: {c}" for g, c in sorted(res["groups"].items())]

    # H4
    lines.append("\nH4: share of each group's activation mass on PubMed sequences (half of all tokens are PubMed)")
    if len(idx["medgemma_only"]) < MIN_GROUP or len(idx["shared"]) < MIN_GROUP:
        res["h4"] = None
        lines.append(f"  Not testable: fewer than {MIN_GROUP} features in a group.")
    else:
        med, sh = (mass[:, idx[g]].sum(1).cpu().numpy().astype(np.float64) for g in ("medgemma_only", "shared"))
        res["h4"] = dict(zip(("medgemma_only", "shared", "difference", "low", "high"), pubmed_share_gap(med, sh, pubmed)))
        h = res["h4"]
        lines.append(f"  MedGemma only {h['medgemma_only']:.3f}, shared {h['shared']:.3f}, difference {h['difference']:+.3f} [{h['low']:+.3f}, {h['high']:+.3f}]")
        lines.append("  H4 is " + ("not tested: the quality bar was not met." if not res["quality_ok"] else "supported." if h["low"] > 0 else "not supported."))

    # Examples: random features from each group, not the best looking ones
    rng, flat = np.random.default_rng(0), torch.tensor([ids for _, ids in hold]).flatten()
    ex = []
    for g in ("gemma_only", "medgemma_only", "shared"):
        for j in rng.choice(idx[g].cpu().numpy(), min(10, len(idx[g])), replace=False):
            ex.append(f"\n{g} feature {j}: MedGemma share {share[j]:.2f}, match {cos[j]:.2f}, refit ratio {ratio[j]:.2f}, active on {int(active[j])} tokens")
            for v, t in zip(top_v[:5, j].tolist(), top_i[:5, j].tolist()):
                if v <= 0:
                    break
                lo = max(t - 20, t // SEQ * SEQ + 1)
                ex.append(f"  {v:7.2f}  {tok.decode(flat[lo:t])!r} [[{tok.decode(flat[t:t + 1])}]] {tok.decode(flat[t + 1:min(t + 6, (t // SEQ + 1) * SEQ)])!r}")
    (OUT / f"{a.tag}_examples.txt").write_text("\n".join(ex), encoding="utf-8")

    # Warfarin (exploratory): features that fire more on the anticoagulation passages than on their matched passages
    def passage(text):
        f = read(tok(text)["input_ids"])[1]
        return (f * w).mean(0), f.max(0).values
    pos, neg = ([passage(t) for t in side] for side in zip(*wd.PAIRS))
    gap = torch.stack([p for p, _ in pos]).mean(0) - torch.stack([p for p, _ in neg]).mean(0)
    counted = torch.tensor(np.isin(group, list(idx)), device=dev)
    order = gap.masked_fill(~counted, -torch.inf).argsort(descending=True)[:20].tolist()
    peak = torch.maximum(top_v[0], torch.stack([m for _, m in pos]).max(0).values)
    res["warfarin"] = [{"feature": j, "gap": gap[j].item(), "group": group[j], "share": share[j].item(), "peak": peak[j].item(),
                        "top_tokens": [tok.decode(flat[t:t + 1]) for t in top_i[:5, j].tolist()]} for j in order]
    same = [j for j in idx[group[order[0]]].tolist() if j not in order] if group[order[0]] in idx else []
    res["control_feature"] = int(rng.choice(same or [j for j in range(n) if j not in order]))  # a random feature from the same group
    lines.append("\nWarfarin (exploratory): features that fire more on the anticoagulation passages")
    lines += [f"  feature {r['feature']:>5} {r['group']:<14} gap {r['gap']:.3f}  top tokens {r['top_tokens']}" for r in res["warfarin"][:10]]

    # Formulas (exploratory): share of activation mass from MedGemma only features, 7 formulas only MedGemma knew vs 11 both knew
    shares = {"main": [], "both": []}
    for item in formula_items():
        f = read(tok(chat(tok, item["prompt"]), add_special_tokens=False)["input_ids"])[1] * w
        shares[item["set"]].append((f[:, idx["medgemma_only"]].sum() / f.sum()).item())
    res["formulas"] = {"main": shares["main"], "both": shares["both"], "gap": mean_gap(np.array(shares["main"]), np.array(shares["both"]))}
    g = res["formulas"]["gap"]
    lines.append(f"\nFormulas (exploratory): MedGemma only share of activation mass, {len(shares['main'])} formulas only MedGemma knew minus "
                 f"{len(shares['both'])} both knew: {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]")

    np.savez(OUT / f"{a.tag}_features.npz", group=group.astype(str), share=share.cpu().numpy(), cos=cos.cpu().numpy(), active=active.cpu().numpy(),
             ratio=ratio.cpu().numpy(), pubmed_mass=mass[torch.tensor(pubmed, device=dev)].sum(0).cpu().numpy(), mass=mass.sum(0).cpu().numpy())
    (OUT / f"{a.tag}_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (OUT / f"{a.tag}_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines).encode("ascii", "backslashreplace").decode())


def steer(a):
    """Add the top warfarin feature's decoder for this model, at multiples of the feature's highest observed value, on
    new tokens only. This pushes the feature up but does not hold it at a fixed value: reading the feature needs both
    models' activations, and only one model is writing. Control: a random feature's direction at the same length."""
    import warfarin_direction as wd
    from run_eval import generate

    from mgi.models import load
    res = json.loads((OUT / f"{a.tag}_analysis.json").read_text(encoding="utf-8"))
    top = res["warfarin"][0]
    ck = torch.load(weights_dir() / f"{a.tag}_seed{SEEDS[0]}.pt", map_location="cpu")
    m = MODELS.index(a.model)
    vec = ck["state"]["dec"][top["feature"], m] / ck["scale"][m] * top["peak"]  # back in the model's own units
    rnd = ck["state"]["dec"][res["control_feature"], m]
    rnd = rnd / rnd.norm() * vec.norm()
    model, tok = load(a.model, a.gpu)
    prompt_len, rows = wd.prompt_length(tok), []
    save = lambda mult, cond, outs: rows.extend({"mult": mult, "cond": cond, "prompt": p, "output": t} for p, (t, _) in zip(wd.TESTS, outs))
    save(0, "none", generate(model, tok, wd.TESTS, a.max_new_tokens, False))
    for mult in MULTS:
        for cond, v in (("feature", vec), ("random", rnd)):
            with wd.steer_new(model, LAYER, v * mult, prompt_len):
                save(mult, cond, generate(model, tok, wd.TESTS, a.max_new_tokens, False))
    (OUT / f"{a.tag}_steer_{a.model}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    lines = [f"{a.model}: feature {top['feature']} ({top['group']}), push length {vec.norm():.1f} per multiple",
             "Each cell: answers (of 6) that name warfarin / use an anticoagulation word / use a clotting word / are broken. Feature vs random."]
    lines += wd.table(rows, lambda r: r["mult"] or None, MULTS, ("feature", "random"), lambda s: f"x{s}")
    (OUT / f"{a.tag}_steer_{a.model}.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines).encode("ascii", "backslashreplace").decode())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["train", "analyze", "steer"])
    p.add_argument("--tag", default="main")
    p.add_argument("--tokens", type=int, default=TOKENS)
    p.add_argument("--holdout", type=int, default=HOLDOUT)
    p.add_argument("--features", type=int, default=FEATURES)
    p.add_argument("--k", type=int, default=K)
    p.add_argument("--seq-batch", type=int, default=8)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--gpu")
    p.add_argument("--max-new-tokens", type=int, default=160)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from mgi.paths import setup
    setup()
    {"train": train, "analyze": analyze, "steer": steer}[a.stage](a)


if __name__ == "__main__":
    main()
