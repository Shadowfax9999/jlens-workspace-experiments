"""Question filter for sensitivity re-reads of the dream 46-2 chain (DREAM_46_2_DROP2_PREREG.md).

DROP_QI=43,47  drops those question ids from every read, after each script's completeness checks
               and positional joins; bootstrap draws then resample the kept ids only.
QK_TAG=...     overrides the output-file suffix (used for the byte-identity verification run).

With DROP_QI unset, nothing changes: scripts keep their original bootstrap expressions and their
original output paths, so registered reads reproduce exactly.
"""
import os

DROP = frozenset(int(x) for x in os.environ.get("DROP_QI", "").replace(" ", "").split(",") if x)
KEEP = [q for q in range(54) if q not in DROP]
_TAG = os.environ.get("QK_TAG")
TAG = _TAG if _TAG is not None else (("_drop" + "-".join(str(q) for q in sorted(DROP))) if DROP else "")


def kept(qi):
    return int(qi) not in DROP


def out(path):
    """The output path for this run: unchanged unless a tag is set."""
    if not TAG:
        return path
    root, ext = os.path.splitext(path)
    return root + TAG + ext


def draw(rng):
    """Bootstrap draw over the kept questions (only called when DROP is non-empty)."""
    return rng.choice(KEEP, len(KEEP), replace=True).tolist()
