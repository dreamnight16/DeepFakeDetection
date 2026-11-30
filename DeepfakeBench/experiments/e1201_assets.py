"""Fit aligned E1201 input bases and quantify their sampling stability."""

import math

import torch

from e0924_export import strict_loader
from e1119_assets import frozen_vision, save_asset
from e1119_model import hooks, projections
from e1124_assets import random_basis
from e1201_protocol import EXTENSIONS, FAMILIES, MAIN, canonical, fold_manifest, key_order
from g21.io import atomic_json, digest, file_digest


def diff_rows(samples):
    fake = samples[:, :, 1:]
    center = fake.mean(dim=2)
    method = ((fake - center[:, :, None]) / math.sqrt(fake.shape[2])).flatten(1, 2)
    common = center - samples[:, :, 0]
    return method, common, center


def family_rows(fake, assignment):
    # Repeating each class mean per method gives the n_c/K weighting.
    same = (assignment[:, :, None] == assignment[:, None, :]).to(fake)
    weight = same / same.sum(dim=-1, keepdim=True)
    family_mean = torch.einsum("gkm,gtmd->gtkd", weight, fake)
    center = fake.mean(dim=2, keepdim=True)
    norm = math.sqrt(fake.shape[2])
    return ((fake - family_mean) / norm).flatten(1, 2), ((family_mean - center) / norm).flatten(1, 2)


def split(method, common, parent=None):
    method = method.flatten(0, 1)
    common = common.flatten(0, 1)
    if parent is None:
        values, vectors = torch.linalg.eigh(method @ method.T)
        lead = values[-16:].flip(0)
        if lead[-1] <= lead[0] * 1e-8:
            raise ValueError("Fewer than 16 numerically positive method directions")
        parent = (method.T @ vectors[:, -16:].flip(1)) / lead.sqrt()
    spots = []
    for rows in (method, common):
        total = rows.square().sum()
        reduced = rows @ parent
        matrix = reduced.T @ reduced
        if total <= 0 or matrix.trace() <= 1e-10 * total:
            raise ValueError("A moment has negligible energy in the parent basis")
        spots.append(matrix / matrix.trace())
    values, directions = torch.linalg.eigh(spots[0] - spots[1])
    gap = float(values[8] - values[7])
    if gap <= 1e-8 * float(values.abs().max()):
        raise ValueError("The two eight-dimensional spaces cannot be separated")
    return parent, parent @ directions[:, 8:], parent @ directions[:, :8], gap


def coverage(basis, parent, method, common):
    def ratio(rows, denominator):
        return float((rows @ basis).square().sum() / denominator) if denominator > 0 else None

    first = ratio(method, method.square().sum())
    second = ratio(common, common.square().sum())
    a = ratio(method, (method @ parent).square().sum())
    b = ratio(common, (common @ parent).square().sum())
    return {"method": first, "common": second, "relative_difference": None if a is None or b is None else a - b}


@torch.no_grad()
def build(run, fold, destination, config, batch_size):
    from experiment_utils import get_train_loader

    manifest = fold_manifest(run, fold)
    path = run / "inputs" / fold / "manifest.json"
    expect = manifest["train_index_sha256"]
    if file_digest(run / "inputs" / fold / "FaceForensics++.json") != expect:
        raise ValueError("Fold training index changed")
    dataset = get_train_loader(config).dataset
    native = {canonical(p) for p in dataset.image_list}
    records, indices, known = [], [], {}
    for pair in (*manifest["fit"], *manifest["holdout"]):
        group = []
        for frame in pair["frames"]:
            row = []
            for record in frame:
                name = canonical(record["frames"][0])
                if name not in native:
                    raise ValueError(f"Fit/holdout frame outside fold training list: {name}")
                if name not in known:
                    known[name] = len(records)
                    records.append(record)
                row.append(known[name])
            group.append(row)
        indices.append(group)
    vision = frozen_vision(config, "cuda:0")
    points = {k: v for k, v in projections(vision) if k.endswith(("q_proj", "out_proj"))}
    if len(points) != 48:
        raise ValueError("Expected 48 CLIP input statistics")
    captured = {k: [] for k in points}
    with hooks() as handles:
        for point, module in points.items():
            def collect(_, args, point=point):
                tensor = args[0]
                if tensor.shape[1:] != (257, 1024):
                    raise ValueError("Invalid encoder token geometry")
                captured[point].append(tensor[:, 1:].float().mean(1).cpu())
            handles.append(module.register_forward_pre_hook(collect))
        for batch in strict_loader(dataset, batch_size, records):
            vision(batch["image"].cuda())
    del vision, points
    lookup = torch.as_tensor(indices, device="cuda")
    generator = torch.Generator().manual_seed(int(digest(["E1131-bootstrap", fold])[:16], 16))
    selection = torch.randint(67, (200, 67), generator=generator).cuda()
    order = sorted(range(67), key=lambda i: digest(["E1131-shuffle-v1", manifest["fit"][i]["group"]]))
    donors = dict(zip(order, order[-1:] + order[:-1]))
    shuffled = [donors[i] for i in range(67)]
    groups = (*manifest["fit"], *manifest["holdout"])
    methods = manifest["methods"]
    labels = [next(i for i, members in enumerate(FAMILIES.values()) if method in members) for method in methods]
    real_assignment = lookup.new_tensor(labels).expand(len(groups), -1)
    perm_assignment = lookup.new_tensor([
        [labels[i] for i in sorted(range(len(methods)),
                                   key=lambda i: key_order("family-label", f"{fold}:{group['group']}:{methods[i]}"))]
        for group in manifest["fit"]
    ])
    files, stats, failures = {}, {}, {}
    for point, features in captured.items():
        sample = torch.cat(features).to(device="cuda", dtype=torch.float64)[lookup]
        method, common, center = diff_rows(sample)
        try:
            parent, high, low, gap = split(method[:67], common[:67])
            shuf_base = center[:67] - sample[:67, :, 0][shuffled]
            _, shuf, _, _ = split(method[:67], shuf_base, parent=parent)
        except ValueError as exc:
            failures[point] = str(exc)
            continue
        axes = {"N0-16": random_basis(1024, 16, f"E1131:{fold}:{point}:N0", "cuda"),
                "N1-16": parent, "M8": parent[:, :8],
                "R8": parent @ random_basis(16, 8, f"E1131:{fold}:{point}:R8", "cuda"),
                "H8": high, "L8": low, "H8-shuf": shuf}
        within, between = family_rows(sample[:, :, 1:], real_assignment)
        perm_within, perm_between = family_rows(sample[:67, :, 1:], perm_assignment)
        wrong_time = center[:67] - sample[:67, :, 0].flip(1)
        fit_cases = (
            (("H8-time",), method[:67], wrong_time),
            (("F-within", "F-between"), within[:67], between[:67]),
            (("F-perm",), perm_within, perm_between),
        )
        entry = {"gap": gap, "held_out": {}, "bootstrap": [], "bootstrap_unestimable": 0,
                 "extensions": {}, "extension_errors": {},
                 "fit_original_two_frame_distance": (sample[:67, 0, 0] - sample[:67, 1, 0]).norm(dim=1).tolist()}
        for arms, first, second in fit_cases:
            try:
                _, upper, lower, separation = split(first, second, parent=parent)
            except ValueError as exc:
                entry["extension_errors"].update({arm: str(exc) for arm in arms})
                continue
            for arm, basis in zip(arms, (upper, lower)):
                axes[arm] = basis
                entry["extensions"][arm] = {
                    "gap": separation, "bootstraps": [], "unestimable_bootstraps": 0,
                    "overlap_with_H8": float((basis.T @ high).square().sum() / 8),
                }
        if set(axes) | set(entry["extension_errors"]) != set(MAIN[1:]):
            raise ValueError("Asset matrix differs from registered arms")
        for first, second in (("H8", "L8"), ("F-within", "F-between")):
            if first in axes and float((axes[first].T @ axes[second]).norm()) > 1e-6:
                raise ValueError(f"{first}/{second}: the two restricted spaces are not orthogonal")
        hold = method[67:].flatten(0, 1), common[67:].flatten(0, 1)
        family_hold = within[67:].flatten(0, 1), between[67:].flatten(0, 1)
        for arm, basis in axes.items():
            if float((basis.T @ basis - torch.eye(basis.shape[1], device=basis.device)).norm()) > 1e-6:
                raise ValueError(f"{point}/{arm}: nonorthogonal basis")
            save_asset(destination / arm, point, basis.float().cpu(), files)
            entry["held_out"][arm] = coverage(basis, parent, *hold)
            if arm in EXTENSIONS:
                entry["extensions"][arm]["held_out_family"] = coverage(basis, parent, *family_hold)
        for rows in selection:
            try:
                alt_parent, alt_h, alt_l, alt_gap = split(method[rows], common[rows])
            except ValueError:
                entry["bootstrap_unestimable"] += 1
                for item in entry["extensions"].values():
                    item["unestimable_bootstraps"] += 1
                continue
            entry["bootstrap"].append([float((high.T @ alt_h).square().sum() / 8),
                                       float((low.T @ alt_l).square().sum() / 8), alt_gap])
            for arms, first, second in fit_cases:
                if arms[0] not in axes:
                    continue
                try:
                    _, alt_upper, alt_lower, alt_separation = split(first[rows], second[rows], parent=alt_parent)
                except ValueError:
                    for arm in arms:
                        entry["extensions"][arm]["unestimable_bootstraps"] += 1
                    continue
                for arm, alternative in zip(arms, (alt_upper, alt_lower)):
                    overlap = float((axes[arm].T @ alternative).square().sum() / 8)
                    entry["extensions"][arm]["bootstraps"].append([overlap, alt_separation])
        stats[point] = entry
    atomic_json(destination / "geometry.json", {"measurements": stats, "unestimable": failures})
    if failures:
        raise ValueError(f"{fold}: basis is not estimable at {len(failures)} statistics points")
    unavailable = {arm: [point for point, entry in stats.items() if arm in entry["extension_errors"]]
                   for arm in EXTENSIONS}
    atomic_json(destination / "complete.json", {"sha256": files, "manifest": file_digest(path),
                                                "unavailable_arms": {k: v for k, v in unavailable.items() if v}})
