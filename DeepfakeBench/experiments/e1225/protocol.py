"""E1225. Keep controls and treatment arms on the same native training stream."""
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = HERE.parent / "e1205"
sys.path[:0] = [str(LEGACY), str(HERE.parent), str(ROOT / "training")]
from e1201_protocol import SEED, active, canonical  # noqa: E402

FRAMES = {"train": 8, "test": 32}


@dataclass(frozen=True)
class Arm:
    objective: str = ""
    shared: bool = False
    feedback: bool = False
    shuffle: bool = False
    factors: tuple = ()
    teacher: str = ''


ARMS = {
    "B00": Arm(),
    "ExtraCE": Arm("ce"),
    "Shuffle": Arm("rank", shuffle=True),
    "Pair": Arm("rank"),
    "Common": Arm("common"),
    "Consistency": Arm("consistency"),
    "Stable": Arm("stable"),
    "Response": Arm("response"),
    "PairStable": Arm("rank_stable"),
    "Feedback": Arm(feedback=True),
    "Shared": Arm(shared=True),
    "SharedFeedback": Arm(shared=True, feedback=True),
    "PairFeedback": Arm("rank", feedback=True),
    "SharedPair": Arm("rank", shared=True),
    "SharedPairFeedback": Arm("rank", shared=True, feedback=True),
}


BASE_ARMS = tuple(ARMS)
FACTORS = ("Decomp", "Grad", "CRE", "Early", "Dual", "KD", "Multi")
ARMS["PlainKD"] = Arm("rank", factors=("PlainKD",), teacher="B00")
for name in FACTORS:
    ARMS[name] = Arm("rank", factors=(name,), teacher="B00" if name == "KD" else "")

# Each contrast changes one mechanism per axis, relative to Pair.
CONTRASTS = {
    "Decomp+Grad": ("Decomp", "Grad"),
    "Decomp+Multi": ("Decomp", "Multi"),
    "Grad+Early": ("Grad", "Early"),
    "CRE+Early": ("CRE", "Early"),
    "Shared+Grad": ("SharedPair", "Grad"),
    "Shared+Decomp": ("SharedPair", "Decomp"),
}
for name, axes in CONTRASTS.items():
    ARMS[name] = Arm("rank", shared="SharedPair" in axes,
                     factors=tuple(axis for axis in axes if axis != "SharedPair"))
TRIPLE = "Shared+Decomp+Grad"
PAIRS = ("Decomp+Grad", "Shared+Grad", "Shared+Decomp")
ARMS[TRIPLE] = Arm("rank", shared=True, factors=("Decomp", "Grad"))
ARMS["DualTeacherKD"] = Arm("rank", factors=("KD",), teacher="Dual")


def requested_arms(chosen):
    if not chosen:
        return list(ARMS)
    controls = {
        **CONTRASTS, TRIPLE: PAIRS, "DualTeacherKD": ("Dual", "KD"),
        "KD": ("PlainKD",), "CRE": ("PairFeedback",), "Multi": ("PairStable",),
        "PairStable": ("Pair", "Stable"), "PairFeedback": ("Pair", "Feedback"),
        "SharedPair": ("Shared", "Pair"), "SharedFeedback": ("Shared", "Feedback"),
        "SharedPairFeedback": ("SharedPair", "SharedFeedback", "PairFeedback"),
        "Common": ("Pair",), "Pair": ("ExtraCE", "Shuffle"),
    }
    needed = {"B00"}
    pending = list(chosen)
    while pending:
        name = pending.pop()
        if name not in needed:
            needed.add(name)
            pending.extend(controls.get(name, ()))
            if ARMS[name].factors:
                pending.append("Pair")
    return [name for name in ARMS if name in needed]


def interaction_pp(rows):
    if "Pair" not in rows:
        return {}
    origin = rows["Pair"]["auc"]
    result = {name: 100 * (rows[name]["auc"] - rows[a]["auc"] - rows[b]["auc"] + origin)
              for name, (a, b) in CONTRASTS.items() if {name, a, b} <= rows.keys()}
    positives = (TRIPLE, "SharedPair", "Decomp", "Grad")
    if set(positives + PAIRS) <= rows.keys():
        result[TRIPLE] = 100 * (sum(rows[k]["auc"] for k in positives)
                                - sum(rows[k]["auc"] for k in PAIRS) - origin)
    return result


def frame_map(record, limit):
    paths = record["frames"][:limit]
    result = {int(PurePosixPath(canonical(p)).stem): p for p in paths}
    if len(result) != len(paths):
        raise ValueError("Duplicate frame ID in FF++ clip")
    return result


def aligned_groups(index, fold, phase="train"):
    """Use E1205's FF++ target convention. Match actual frame IDs, never array positions."""
    limit = FRAMES[phase]
    methods = active(fold)
    clips = {m: index[m][phase]["c23"] for m in ("FF-real", *methods)}
    reals = {k: frame_map(v, limit) for k, v in clips["FF-real"].items()}
    coverage = {}
    for m in methods:
        matched = sum(len(frame_map(v, limit).keys() & reals.get(k.split("_")[0], {}).keys())
                      for k, v in clips[m].items())
        coverage[m] = {"eligible": sum(len(v["frames"][:limit]) for v in clips[m].values()),
                       "matched": matched}
    groups = {}
    for seq in sorted(set.intersection(*(set(clips[m]) for m in methods))):
        source = seq.split("_")[0]
        if source not in reals:
            continue
        maps = [reals[source], *(frame_map(clips[m][seq], limit) for m in methods)]
        ids = sorted(set.intersection(*(set(d) for d in maps)))
        if ids:
            groups.setdefault(source, []).extend(tuple(d[i] for d in maps) for i in ids)
    if len(groups) < 2:
        raise ValueError("Need two distinct FF++ targets with common frame IDs")
    coverage.update(common_sources=len(groups), common_frames=sum(map(len, groups.values())))
    return groups, coverage


def sample(groups, sources, step):
    rng = random.Random(SEED + step)
    return [rng.choice(groups[s]) for s in rng.sample(sources, 2)]
