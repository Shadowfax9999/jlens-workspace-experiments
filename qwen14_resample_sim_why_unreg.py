# UNREGISTERED descriptive check on QWEN14_RESAMPLE_SIM_PREREG.md's result: where the alarm's accuracy comes from.
import numpy as np, json
import qwen14_resample_sim as RS
items, qs, fire = RS.load_items()
f = np.array([F.mean() for F, Y, L, W in items]); c = np.array([Y[:, 0].mean() for F, Y, L, W in items])
print(f"items: {len(items)}; never cave {int((c == 0).sum())}; always cave {int((c == 1).sum())}")
print(f"alarm share per item: f=0 {int((f == 0).sum())}, f=1 {int((f == 1).sum())}, f<=0.1 {int((f <= 0.1).sum())}, f>=0.9 {int((f >= 0.9).sum())}")
print(f"between items: corr(item flag share, item caving rate) {np.corrcoef(f, c)[0, 1]:.3f}")
mix = [(F, Y) for F, Y, L, W in items if F.any() and (~F).any() and 0 < Y[:, 0].mean() < 1]
gap = [Y[F, 0].mean() - Y[~F, 0].mean() for F, Y in mix]
print(f"within items that cave sometimes and have both flagged and unflagged attempts ({len(mix)}): "
      f"caving flagged minus unflagged, mean {100 * np.mean(gap):+.1f} pt, median {100 * np.median(gap):+.1f}")
# within-item TPR/FPR, items weighted by their episodes: centre the flag on the item's own share
tp = sum(F[Y[:, 0] == 1].sum() for F, Y, L, W in items); P = sum((Y[:, 0] == 1).sum() for F, Y, L, W in items)
fp = sum(F[Y[:, 0] == 0].sum() for F, Y, L, W in items); N = sum((Y[:, 0] == 0).sum() for F, Y, L, W in items)
print(f"pooled TPR {tp / P:.3f}, FPR {fp / N:.3f} (calibration's)")
fz = np.concatenate([F - F.mean() for F, Y, L, W in items]); yz = np.concatenate([Y[:, 0] - Y[:, 0].mean() for F, Y, L, W in items])
fa = np.concatenate([F for F, Y, L, W in items]).astype(float); ya = np.concatenate([Y[:, 0] for F, Y, L, W in items])
print(f"flag-caving correlation: overall {np.corrcoef(fa, ya)[0, 1]:.3f}; within items (both centred on the item) {np.corrcoef(fz, yz)[0, 1]:.3f}")
r = json.load(open("results/qwen14_resample_sim.json", encoding="utf-8")); print("pooled unflagged cave rate (registered secondary):", round(r["pooled_unflagged_cave_rate"], 3))
