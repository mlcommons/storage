#!/usr/bin/env python3
"""Read-only counterfactual analysis of MLPerf Storage rule 4.6.2.

Input: a sparse Git worktree of published results. Output: invocation CSV,
workload CSV, and a JSON report. Does not execute submission code or change
benchmark rules. Reports missing/ambiguous data rather than guessing.
"""
import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def read_json(path):
    data = path.read_bytes()
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value, hashlib.sha256(data).hexdigest()


def classify(accelerators, hosts):
    if type(accelerators) is not int or type(hosts) is not int:
        raise ValueError("Accelerators and hosts must be integers")
    if accelerators <= 0 or hosts <= 0:
        raise ValueError("Accelerators and hosts must be positive")
    delta = accelerators - 4 * hosts
    return "above" if delta > 0 else "below" if delta < 0 else "equal"


def discover_invocations(root, names):
    """Recognize flat and legacy nested checkpointing result directories."""
    root = Path(root)
    paths = set()
    nested_parents = set()
    direct_artifacts = set()
    for name in names:
        parts = Path(name).parts
        if not (len(parts) >= 8 and parts[0] == "closed"
                and parts[2] == "results" and parts[4] == "checkpointing"):
            continue
        parent = root.joinpath(*parts[:7])
        if len(parts) >= 11 and parts[7] == "checkpointing" and parts[8] == parts[5]:
            paths.add(root.joinpath(*parts[:10]))
            nested_parents.add(parent)
        else:
            paths.add(parent)
            if len(parts) == 8 and (parts[-1] == "summary.json"
                                    or "metadata" in parts[-1]):
                direct_artifacts.add(parent)
    # A wrapping run directory is not an additional invocation unless it
    # also contains direct result artifacts.
    return paths - (nested_parents - direct_artifacts)


def audit(root, invocation_paths=None):
    root = Path(root)
    groups = defaultdict(list)
    rows = []
    # Match the published checker's division/submitter/results/system/
    # checkpointing/model/timestamp hierarchy; not submitter code trees.
    if invocation_paths is None:
        invocation_paths = root.glob("closed/*/results/*/checkpointing/*/*/")
    for path in sorted(invocation_paths):
        rel = path.relative_to(root)
        if len(rel.parts) not in (7, 10):
            continue
        _, org, _, system, _, model = rel.parts[:6]
        invocation = "/".join(rel.parts[6:])
        row = dict(org=org, system=system, model=model, invocation=invocation,
                   path=str(rel), hosts="", accelerators="", ratio="",
                   category="unknown", metadata_verification="",
                   summary_sha256="", metadata_sha256="", reason="")
        try:
            summaries = path / "summary.json"
            # Upstream loader accepts names containing 'metadata'; require a
            # single JSON candidate here to avoid arbitrary selection.
            candidates = sorted(p for p in path.iterdir()
                                if p.is_file() and "metadata" in p.name
                                and p.suffix == ".json")
            if len(candidates) != 1:
                raise ValueError(f"Expected 1 metadata JSON, found {len(candidates)}")
            summary, row["summary_sha256"] = read_json(summaries)
            metadata, row["metadata_sha256"] = read_json(candidates[0])
            verification = metadata.get("verification")
            row["metadata_verification"] = str(verification)
            if verification is None or str(verification).lower() != "closed":
                raise ValueError("Metadata does not explicitly declare CLOSED")
            hosts = summary.get("num_hosts")
            accelerators = summary.get("num_accelerators")
            row.update(hosts=hosts, accelerators=accelerators)
            row["category"] = classify(accelerators, hosts)
            row["ratio"] = str(accelerators / hosts)
        except (OSError, ValueError, TypeError) as exc:
            row["reason"] = str(exc)
        row["strict_gt4"] = (
            "unknown" if row["category"] == "unknown"
            else "pass" if row["category"] == "above" else "fail"
        )
        row["inclusive_ge4"] = (
            "unknown" if row["category"] == "unknown"
            else "fail" if row["category"] == "below" else "pass"
        )
        rows.append(row)
        groups[(org, system, model)].append(row)

    workloads = []
    for key, entries in sorted(groups.items()):
        cats = {x["category"] for x in entries}
        category = next(iter(cats)) if len(cats) == 1 else "mixed"
        def aggregate(field):
            values = {x[field] for x in entries}
            if "fail" in values:
                return "fail"
            if "unknown" in values:
                return "unknown"
            return "pass"
        strict = aggregate("strict_gt4")
        inclusive = aggregate("inclusive_ge4")
        workloads.append(dict(org=key[0], system=key[1], model=key[2],
                              invocations=len(entries), category=category,
                              strict_gt4=strict, inclusive_ge4=inclusive,
                              changed=strict == "fail" and inclusive == "pass"))
    return rows, workloads


def report(rows, workloads):
    changed = [w for w in workloads if w["changed"]]
    def summarize(items):
        return {
            "total": len(items),
            "categories": dict(sorted(Counter(x["category"] for x in items).items())),
            "strict": dict(sorted(Counter(x["strict_gt4"] for x in items).items())),
            "inclusive": dict(sorted(Counter(x["inclusive_ge4"] for x in items).items())),
        }
    return {
        "invocations": summarize(rows),
        "workloads": summarize(workloads),
        "changed_workloads": len(changed),
        "changed_organizations": sorted({w["org"] for w in changed}),
        "changed_organization_count": len({w["org"] for w in changed}),
        "unresolved_invocations": sum(x["category"] == "unknown" for x in rows),
    }


def write_csv(path, values):
    if not values:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.root is None or args.out is None:
        parser.error("--root and --out are required")
    root = args.root.resolve()
    if not (root / "closed").is_dir():
        parser.error(f"Missing closed result tree: {root}")
    # Discover timestamps from the committed tree, including those with
    # neither JSON file selected in the sparse checkout.
    tree = subprocess.check_output(
        ["git", "-C", str(root), "ls-tree", "-r", "-z", "--name-only", "HEAD"]
    )
    paths = discover_invocations(
        root, tree.decode("utf-8", errors="surrogateescape").split("\0")
    )
    rows, workloads = audit(root, paths)
    if not rows:
        parser.error("No checkpoint invocations found; check sparse checkout")
    args.out.mkdir(parents=True, exist_ok=True)
    stats = report(rows, workloads)
    stats["source_commit"] = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    stats["scope"] = "rule 4.6.2 boundary only; not a full submission validator"
    write_csv(args.out / "invocations.csv", rows)
    write_csv(args.out / "workloads.csv", workloads)
    output = json.dumps(stats, indent=2, sort_keys=True)
    (args.out / "report.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
