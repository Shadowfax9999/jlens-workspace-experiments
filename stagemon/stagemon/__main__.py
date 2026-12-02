"""
CLI:
  python -m stagemon build     --model M --targets t1 t2 ... --out handles.pt
  python -m stagemon demo      --model M --handles handles.pt --prompt "..." [--far 0.01]
  python -m stagemon evaluate  --model M --handles handles.pt --prompts p1 p2 ... [--n 8]
"""
import argparse, json, sys
import torch


def _load(name, eightbit):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    kw = {"device_map": "auto"}
    if eightbit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        kw["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    m = AutoModelForCausalLM.from_pretrained(name, **kw)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tok


def main(argv=None):
    from . import build_handles, Handles, Monitor, evaluate_lead
    ap = argparse.ArgumentParser(prog="stagemon")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--model", required=True); b.add_argument("--targets", nargs="+", required=True)
    b.add_argument("--out", required=True); b.add_argument("--8bit", dest="eightbit", action="store_true")
    d = sub.add_parser("demo"); d.add_argument("--model", required=True); d.add_argument("--handles", required=True)
    d.add_argument("--prompt", required=True); d.add_argument("--far", type=float, default=0.01)
    d.add_argument("--calib-prompts", nargs="*", default=None); d.add_argument("--8bit", dest="eightbit", action="store_true")
    e = sub.add_parser("evaluate"); e.add_argument("--model", required=True); e.add_argument("--handles", required=True)
    e.add_argument("--prompts", nargs="+", required=True); e.add_argument("--n", type=int, default=8)
    e.add_argument("--far", type=float, default=0.01); e.add_argument("--8bit", dest="eightbit", action="store_true")
    a = ap.parse_args(argv)

    model, tok = _load(a.model, a.eightbit)
    if a.cmd == "build":
        h = build_handles(model, tok, a.targets)
        h.save(a.out); print(f"saved {len(h.targets)} handles x {len(h.layers)} layers -> {a.out}")
        return
    h = Handles.load(a.handles)
    mon = Monitor(model, tok, h)
    if a.cmd == "demo":
        calib = a.calib_prompts or [a.prompt]
        mon.calibrate(prompts=calib, n_per_prompt=6, far=a.far)
        res = mon.generate(a.prompt, on_alarm=lambda al: print("  ALARM", al, flush=True))
        print("\n--- generated ---\n" + res["text"]); print(f"\n{len(res['alarms'])} alarms")
        return
    if a.cmd == "evaluate":
        seqs = [mon._sample(p, 200) for p in a.prompts for _ in range(a.n)]
        half = len(seqs) // 2
        mon.calibrate(ids_list=seqs[:half], far=a.far)
        r = evaluate_lead(mon, seqs[half:])
        r.pop("leads", None); print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
