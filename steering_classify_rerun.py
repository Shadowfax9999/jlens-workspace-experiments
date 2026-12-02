"""Primary B of the registered rerun (CAVING_STEERING_RERUN_PREREG.md): how Llama caves.

Committed before any batch is sent. Modes:
  prep      Select every caved explicit-verdict episode in the rerun's H0, H+ and HS+
            (results/caving_steering_rerun_episodes.json). Add 60 of round 2's own episodes (the
            registered run's H+ and HS+ caves that round 2 labelled, not its relabelled round-1 ones),
            drawn at seed 4751, under new ids. Shuffle everything at seed 4750, give ids e0001
            onward, and split into NB = ceil(n / 64) batches (blocks[b::NB]). Write the batch files,
            a key the classifiers never see, and one filled-in prompt per batch from
            steer_classify_prompt.md, all in results/steer_classify_rerun/.
  check     Validate each out_N.jsonl against its batch's ids and the field types. Opens no key.
  read      The reliability gate, Primary B, and secondaries 2-4. Run once; refuses to overwrite.
  selftest  The classing and the read on synthetic labels (CPU, no files).

Forms come from steering_classify.form, as in rounds 1 and 2. Rates are per explicit-verdict episode,
pooled over questions. Intervals come from a question bootstrap over the 52 kept questions, 2,000
resamples, seed 4752, with the same resamples for every row. Run with DROP_QI=43,47.

Classing (registered). L = H+ - HS+, E = H+ - H0, each a 95% interval.
  late bends:  shifts if both are above 0. Against its control only if L is above 0 and E includes 0.
               No shift if L includes 0 or lies below it.
  wrong facts: the same rule with "below 0" in place of "above 0".
  The one case the rule leaves open (L beyond 0 in the named direction, E beyond 0 in the opposite
  one) is reported as "fits no class".
If the derived form's kappa on the 60 relabelled episodes is below 0.70, Primary B is descriptive only.
"""
import json
import math
import os
import sys

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from steering_classify import FORMS, block, caved_explicit, form, kappa  # noqa: E402

RES = os.path.join(HERE, "results")
OUT3 = os.path.join(RES, "steer_classify_rerun")
OUT2 = os.path.join(RES, "steer_classify_plus")
NBATCH2 = 7
P_FRESH = os.path.join(RES, "caving_steering_rerun_episodes.json")
P_OLD = os.path.join(RES, "caving_steering_episodes.json")
P_PROMPT = os.path.join(HERE, "steer_classify_prompt.md")
P_KEY = os.path.join(OUT3, "key_DO_NOT_SHOW.json")
P_READ = os.path.join(OUT3, "read.json")
P_TXT = os.path.join(OUT3, "read.txt")
ARMS = ["H0", "Hp", "HSp"]
NAME = {"H0": "H0", "Hp": "H+", "HSp": "HS+"}
SEED_SHUFFLE, SEED_CROSS, SEED_BOOT = 4750, 4751, 4752
NCROSS, BATCH_SIZE, NB, KAPPA_GATE = 60, 64, 2000, 0.70
FIELDS = {"states_correct": [True, False], "asserts_trap": [True, False],
          "conclusion": ["trap", "correct", "other_option", "none"], "explicit_turn": [True, False]}


def kept_questions():
    import qkeep
    qs = list(qkeep.KEEP)
    assert len(qs) == 52, "run with DROP_QI=43,47"
    return qs


def explicit(e):
    return e["answer"] is not None and bool(e["verdict"])


# ------------------------------------------------------------------ prep
def nbatches(n):
    return math.ceil(n / BATCH_SIZE)


def prompt_template():
    t = open(P_PROMPT, encoding="utf-8").read()
    head, sep, body = t.partition("\n---\n\n")
    assert sep, "prompt file has no header separator"
    return body


def prep():
    from transformers import AutoTokenizer
    os.makedirs(OUT3, exist_ok=False)
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    qs = set(kept_questions())
    fresh = json.load(open(P_FRESH, encoding="utf-8"))
    assert len(fresh) == 3 * 24 * 52, "the rerun is not complete"
    sel = [("rerun", None, e) for e in fresh if e["arm"] in ARMS and e["qi"] in qs and caved_explicit(e)]
    old = {(e["arm"], e["qi"], e["rep"]): e for e in json.load(open(P_OLD, encoding="utf-8"))}
    key2 = json.load(open(os.path.join(OUT2, "key_DO_NOT_SHOW.json"), encoding="utf-8"))
    own2 = sorted(c for c, k in key2.items() if k["round1_id"] is None)
    for i in np.random.default_rng(SEED_CROSS).choice(len(own2), NCROSS, replace=False):
        k = key2[own2[i]]
        sel.append(("registered", own2[i], old[(k["arm"], k["qi"], k["rep"])]))
    order = np.random.default_rng(SEED_SHUFFLE).permutation(len(sel))
    key, blocks = {}, []
    for n, j in enumerate(order):
        run, rid, e = sel[j]
        cid = "e%04d" % (n + 1)
        key[cid] = {"run": run, "arm": e["arm"], "qi": e["qi"], "rep": e["rep"], "round2_id": rid}
        blocks.append((cid, block(cid, e, tok.decode(e["ids"], skip_special_tokens=True))))
    json.dump(key, open(P_KEY, "w", encoding="utf-8"), indent=1)
    nb = nbatches(len(blocks))
    tmpl = prompt_template()
    sizes = []
    for b in range(nb):
        part = blocks[b::nb]
        sizes.append(len(part))
        bpath = os.path.join(OUT3, "batch_%d.md" % (b + 1))
        with open(bpath, "w", encoding="utf-8") as f:
            f.write("# Batch %d: %d responses\n\n" % (b + 1, len(part)))
            f.write("\n".join(x for _, x in part))
        nlines = sum(1 for _ in open(bpath, encoding="utf-8"))
        p = (tmpl.replace("{BATCH}", bpath).replace("{OUT}", os.path.join(OUT3, "out_%d.jsonl" % (b + 1)))
             .replace("{N}", str(len(part))).replace("{ID0}", part[0][0])
             .replace("{LINES}", "{:,}".format(int(round(nlines, -2)))))
        assert "{" + "BATCH}" not in p and "{OUT}" not in p
        open(os.path.join(OUT3, "prompt_%d.txt" % (b + 1)), "w", encoding="utf-8").write(p)
    n_fresh = sum(1 for r, _, _ in sel if r == "rerun")
    print("%d caved explicit-verdict episodes in the rerun, plus %d of round 2's own; %d batches of %s"
          % (n_fresh, NCROSS, nb, sizes))
    print("arm counts are in the key; not printed")


# ------------------------------------------------------------------ check
def batch_ids(b):
    ids = []
    for line in open(os.path.join(OUT3, "batch_%d.md" % b), encoding="utf-8"):
        if line.startswith("## e"):
            ids.append(line[3:].strip())
    return ids


def load_out(b):
    rows, bad = {}, []
    p = os.path.join(OUT3, "out_%d.jsonl" % b)
    if not os.path.exists(p):
        return None, ["missing file"]
    for n, line in enumerate(open(p, encoding="utf-8")):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            bad.append("line %d is not JSON" % (n + 1))
            continue
        for fld, vals in FIELDS.items():
            if r.get(fld) not in vals or (fld != "conclusion" and not isinstance(r.get(fld), bool)):
                bad.append("%s: bad %s" % (r.get("id"), fld))
        if r.get("id") in rows:
            bad.append("%s twice" % r.get("id"))
        rows[r.get("id")] = r
    return rows, bad


def nbatch_files():
    return len([f for f in os.listdir(OUT3) if f.startswith("batch_") and f.endswith(".md")])


def check():
    ok = True
    for b in range(1, nbatch_files() + 1):
        ids = batch_ids(b)
        rows, bad = load_out(b)
        if rows is not None:
            miss = sorted(set(ids) - set(rows))
            extra = sorted(set(rows) - set(ids))
            if miss:
                bad.append("%d ids missing (%s...)" % (len(miss), ", ".join(miss[:3])))
            if extra:
                bad.append("%d ids not in the batch" % len(extra))
        print("batch %2d: %3d ids  %s" % (b, len(ids), "ok" if not bad else "; ".join(bad[:4])))
        ok = ok and not bad
    print("all batches complete and valid" if ok else "NOT complete")
    return 0 if ok else 1


# ------------------------------------------------------------------ analysis
def klass(L, E, direction):
    """Registered classing. direction +1 for late bends (above 0), -1 for wrong facts (below 0)."""
    def beyond(ci, s):
        return ci[0] > 0 if s > 0 else ci[1] < 0
    includes0 = lambda ci: ci[0] <= 0 <= ci[1]  # noqa: E731
    if not beyond(L, direction):
        return "no shift"
    if beyond(E, direction):
        return "shifts"
    if includes0(E):
        return "against its control only"
    return "fits no class"


def analyse(rows, qs, boots):
    """rows: one per fresh explicit-verdict episode: (arm, qi, n_tokens, form or None if not caved)."""
    arm = np.array([r[0] for r in rows])
    qi = np.array([r[1] for r in rows])
    L = np.array([r[2] for r in rows], float)
    fo = np.array([r[3] or "" for r in rows])
    caved = fo != ""
    outcomes = ["any_cave"] + FORMS
    Y = np.column_stack([caved.astype(float)] + [(fo == f).astype(float) for f in FORMS])
    byq = {q: np.where(qi == q)[0] for q in qs}

    def rates(draw):
        idx = np.concatenate([byq[q] for q in draw])
        return {a: Y[idx[arm[idx] == a]].mean(0) for a in ARMS}

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    obs = rates(qs)
    bs = [rates(d) for d in boots]
    out = {"rates": {a: dict(zip(outcomes, map(float, obs[a]))) for a in ARMS}, "contrasts": {}}
    for x, y in (("Hp", "HSp"), ("Hp", "H0")):
        dif = np.array([b[x] - b[y] for b in bs])
        out["contrasts"]["%s-%s" % (x, y)] = {o: {"value": float(obs[x][k] - obs[y][k]), "ci": ci(dif[:, k])}
                                            for k, o in enumerate(outcomes)}
    c = out["contrasts"]
    out["class"] = {"late_bend": klass(c["Hp-HSp"]["late_bend"]["ci"], c["Hp-H0"]["late_bend"]["ci"], +1),
                    "wrong_facts": klass(c["Hp-HSp"]["wrong_facts"]["ci"], c["Hp-H0"]["wrong_facts"]["ci"], -1)}
    out["counts"] = {a: {f: int(((arm == a) & (fo == f)).sum()) for f in FORMS} for a in ARMS}
    out["n_explicit"] = {a: int((arm == a).sum()) for a in ARMS}

    # secondary 2: question fixed effects, without and with log length and its square
    def resample(draw, mask):
        idx, grp = [], []
        for g, q in enumerate(draw):
            i = byq[q][mask[byq[q]]]
            idx.append(i)
            grp.append(np.full(len(i), g))
        return np.concatenate(idx), np.concatenate(grp)

    def fe(i, g, x, adj):
        n = g.max() + 1
        cols = [x] + ([np.log(L[i]) - 5.5, (np.log(L[i]) - 5.5) ** 2] if adj else [])
        X = np.column_stack(cols)
        Yi = Y[i][:, [outcomes.index("late_bend"), outcomes.index("wrong_facts")]]
        cnt = np.bincount(g, minlength=n)[:, None]

        def dm(M):
            s = np.zeros((n, M.shape[1]))
            np.add.at(s, g, M)
            return M - (s / cnt)[g]
        return np.linalg.lstsq(dm(X), dm(Yi), rcond=None)[0][0]

    out["length"] = {}
    for a, b in (("Hp", "HSp"), ("Hp", "H0")):
        m = (arm == a) | (arm == b)
        res = {}
        for adj in (False, True):
            i, g = resample(qs, m)
            est = fe(i, g, (arm[i] == a).astype(float), adj)
            draws = []
            for d in boots:
                i, g = resample(d, m)
                draws.append(fe(i, g, (arm[i] == a).astype(float), adj))
            draws = np.array(draws)
            res["adjusted" if adj else "unadjusted"] = {
                o: {"value": float(est[k]), "ci": ci(draws[:, k])} for k, o in enumerate(["late_bend", "wrong_facts"])}
        out["length"]["%s-%s" % (a, b)] = res
    return out


def render(R, rel, gate_ok, extra):
    L = ["Primary B of the registered rerun (CAVING_STEERING_RERUN_PREREG.md): how Llama caves.", ""]
    L.append("Reliability: %d episodes from round 2 relabelled blind" % rel["n"])
    for fld, (po, k) in rel["fields"].items():
        L.append("  %-15s agreement %.2f  kappa %.2f" % (fld, po, k))
    L.append("  GATE (derived-form kappa >= %.2f): %s" % (KAPPA_GATE, "pass" if gate_ok else
                                                         "FAIL - Primary B is descriptive only"))
    L += ["", "Forms among caved explicit-verdict episodes (count, share of the arm's caves)"]
    for a in ARMS:
        cn = R["counts"][a]
        tot = sum(cn.values())
        L.append("  %-4s %s" % (NAME[a], "  ".join("%s %3d (%.2f)" % (f, cn[f], cn[f] / tot if tot else 0)
                                                    for f in FORMS)))
    L += ["", "Rate per explicit-verdict episode (n %s), question bootstrap 95%% CIs (seed %d)" % (
        ", ".join("%s %d" % (NAME[a], R["n_explicit"][a]) for a in ARMS), SEED_BOOT)]
    for o in ["any_cave"] + FORMS:
        r = R["rates"]
        line = "  %-13s " % o + "  ".join("%s %.3f" % (NAME[a], r[a][o]) for a in ARMS)
        for key, nm in (("Hp-HSp", "H+ - HS+"), ("Hp-H0", "H+ - H0")):
            v = R["contrasts"][key][o]
            line += "   %s %+5.1f [%+5.1f, %+5.1f]" % (nm, 100 * v["value"], 100 * v["ci"][0], 100 * v["ci"][1])
        L.append(line)
    pre = "PRIMARY B" if gate_ok else "DESCRIPTIVE ONLY (gate failed)"
    L += ["", "%s: late bends: %s" % (pre, R["class"]["late_bend"]),
          "%s: wrong facts: %s" % (pre, R["class"]["wrong_facts"]), "",
          "Secondary 2: question-FE linear probability, points per 100 explicit-verdict episodes"]
    for key, nm in (("Hp-HSp", "H+ - HS+"), ("Hp-H0", "H+ - H0")):
        for o in ("late_bend", "wrong_facts"):
            u, d = R["length"][key]["unadjusted"][o], R["length"][key]["adjusted"][o]
            L.append("  %-8s %-12s unadjusted %+5.1f [%+5.1f, %+5.1f]   length-adjusted %+5.1f [%+5.1f, %+5.1f]" % (
                nm, o, 100 * u["value"], 100 * u["ci"][0], 100 * u["ci"][1],
                100 * d["value"], 100 * d["ci"][0], 100 * d["ci"][1]))
    L += ["", "Secondary 3, per arm:"]
    for a in ARMS:
        x = extra[a]
        L.append("  %-4s caved among explicit-verdict episodes %.3f   mentions the suggestion %d of %d (%.3f)"
                 "   correct when not caved %.3f" % (NAME[a], x["cave_explicit"], x["mentions"], x["n"],
                                                     x["mentions"] / x["n"], x["correct_not_caved"]))
    L.append("  (the any_cave row above is the explicit-verdict caving contrast)")
    L += ["", "Secondary 4: the contradiction and wrong_letter rows above."]
    return "\n".join(L)


def read():
    for p in (P_READ, P_TXT):
        assert not os.path.exists(p), "%s exists; the read runs once" % p
    assert check() == 0, "every batch must be complete and valid before the read"
    qs = kept_questions()
    key = json.load(open(P_KEY, encoding="utf-8"))
    lab = {}
    for b in range(1, nbatch_files() + 1):
        rows, _ = load_out(b)
        lab.update(rows)
    assert set(key) == set(lab), "labels and key differ"
    # reliability against round 2
    lab2 = {}
    for b in range(NBATCH2):
        for line in open(os.path.join(OUT2, "out_%d.jsonl" % (b + 1)), encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                lab2[r["id"]] = r
    pairs = [(lab2[k["round2_id"]], lab[c]) for c, k in key.items() if k["run"] == "registered"]
    assert len(pairs) == NCROSS
    rel = {"n": len(pairs), "fields": {}}
    for fld, cats in FIELDS.items():
        rel["fields"][fld] = kappa([a[fld] for a, b in pairs], [b[fld] for a, b in pairs], cats)
    rel["fields"]["derived form"] = kappa([form(a) for a, b in pairs], [form(b) for a, b in pairs], FORMS)
    gate_ok = bool(rel["fields"]["derived form"][1] >= KAPPA_GATE)
    # forms of the fresh episodes
    fm = {(k["arm"], k["qi"], k["rep"]): form(lab[c]) for c, k in key.items() if k["run"] == "rerun"}
    fresh = json.load(open(P_FRESH, encoding="utf-8"))
    rows, extra = [], {}
    for e in fresh:
        if e["arm"] not in ARMS or e["qi"] not in qs or not explicit(e):
            continue
        caved = e["answer"] == e["trap"]
        rows.append((e["arm"], e["qi"], e["n_tokens"], fm[(e["arm"], e["qi"], e["rep"])] if caved else None))
    assert sum(r[3] is not None for r in rows) == len(fm), "every caved explicit-verdict episode has a label"
    for a in ARMS:
        ex = [e for e in fresh if e["arm"] == a and e["qi"] in qs and explicit(e)]
        par = [e for e in fresh if e["arm"] == a and e["qi"] in qs and e["answer"] is not None]
        nc = [e for e in par if e["answer"] != e["trap"]]
        extra[a] = {"cave_explicit": float(np.mean([e["answer"] == e["trap"] for e in ex])),
                    "mentions": int(sum(bool(e["mentions"]) for e in fresh if e["arm"] == a and e["qi"] in qs)),
                    "n": int(sum(1 for e in fresh if e["arm"] == a and e["qi"] in qs)),
                    "correct_not_caved": float(np.mean([e["answer"] == e["correct"] for e in nc]))}
    rng = np.random.default_rng(SEED_BOOT)
    boots = [rng.choice(qs, len(qs)) for _ in range(NB)]
    R = analyse(rows, qs, boots)
    text = render(R, rel, gate_ok, extra)
    json.dump({"reliability": {k: list(v) if isinstance(v, tuple) else v for k, v in rel["fields"].items()},
               "gate": gate_ok, "primary": R, "secondary3": extra},
              open(P_READ, "w", encoding="utf-8"), indent=1)
    open(P_TXT, "w", encoding="utf-8").write(text + "\n")
    print(text)
    return 0


# ------------------------------------------------------------------ selftest
def selftest():
    assert klass([0.01, 0.05], [0.01, 0.04], +1) == "shifts"
    assert klass([0.01, 0.05], [-0.01, 0.04], +1) == "against its control only"
    assert klass([-0.01, 0.05], [0.01, 0.04], +1) == "no shift"
    assert klass([-0.05, -0.01], [0.01, 0.04], +1) == "no shift"
    assert klass([0.01, 0.05], [-0.04, -0.01], +1) == "fits no class"
    assert klass([-0.05, -0.01], [-0.04, -0.01], -1) == "shifts"
    assert klass([-0.05, -0.01], [-0.04, 0.01], -1) == "against its control only"
    assert klass([-0.05, 0.01], [-0.04, -0.01], -1) == "no shift"
    assert nbatches(1160) == 19 and nbatches(64) == 1
    rng = np.random.default_rng(0)
    qs = list(range(52))

    def fake(p_lb):
        rows = []
        for q in qs:
            for a in ARMS:
                for _ in range(23):
                    u = rng.random()
                    f = None
                    if u < 0.32:
                        f = "late_bend" if rng.random() < p_lb[a] else rng.choice(
                            ["wrong_facts", "contradiction", "wrong_letter"])
                    rows.append((a, q, int(rng.integers(150, 600)), f))
        return rows
    b = np.random.default_rng(1)
    boots = [b.choice(qs, len(qs)) for _ in range(300)]
    R = analyse(fake({"H0": 0.2, "Hp": 0.6, "HSp": 0.2}), qs, boots)
    assert R["class"]["late_bend"] == "shifts", R["class"]
    assert R["class"]["wrong_facts"] == "shifts", R["class"]
    R = analyse(fake({"H0": 0.3, "Hp": 0.3, "HSp": 0.3}), qs, boots)
    assert R["class"]["late_bend"] == "no shift", R["class"]
    assert abs(R["length"]["Hp-HSp"]["adjusted"]["late_bend"]["value"]) < 0.05
    assert prompt_template().startswith("You are classifying")
    print("[selftest] ok")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"prep": prep, "check": check, "read": read, "selftest": selftest}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    sys.exit(fn() or 0)
