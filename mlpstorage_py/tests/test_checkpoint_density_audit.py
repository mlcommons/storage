"""Tests for the read-only checkpoint density audit."""

import json
import tempfile
import unittest
from pathlib import Path

from mlpstorage_py.submission_checker.tools.audit_checkpoint_density import (
    audit, classify, discover_invocations, report,
)


class TestAudit(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(classify(7, 2), "below")
        self.assertEqual(classify(8, 2), "equal")
        self.assertEqual(classify(9, 2), "above")
        self.assertEqual(classify(5, 1), "above")
        self.assertEqual(classify(4, 1), "equal")

    def test_bad_values(self):
        for a, h in [(8, 0), (8, -1), (None, 2), (8.0, 2), (True, 1), (0, 1)]:
            with self.subTest(a=a, h=h), self.assertRaises(ValueError):
                classify(a, h)

    def test_multiple_invocations_and_organizations(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def add(org, system, model, run, a, h, division="CLOSED"):
                p = root / "closed" / org / "results" / system / "checkpointing" / model / run
                p.mkdir(parents=True)
                (p / "summary.json").write_text(json.dumps(
                    {"num_accelerators": a, "num_hosts": h}))
                (p / "run_metadata.json").write_text(json.dumps(
                    {"verification": division}))
            for run in ["write", "read"]:
                add("OrgA", "system1", "llama3-8b", run, 8, 2)
            add("OrgA", "system2", "llama3-70b", "combined", 64, 16)
            add("OrgB", "system", "llama3-8b", "combined", 8, 8)
            add("OrgC", "system", "llama3-8b", "combined", 8, 1, "OPEN")
            add("OrgD", "system", "llama3-8b", "write", 8, 2)
            add("OrgD", "system", "llama3-8b", "read", 8, 4)
            rows, workloads = audit(root)
            stats = report(rows, workloads)
            self.assertEqual(len(rows), 7)
            self.assertEqual(len(workloads), 5)
            self.assertEqual(stats["changed_workloads"], 2)
            self.assertEqual(stats["changed_organization_count"], 1)
            self.assertEqual(stats["unresolved_invocations"], 1)
            self.assertEqual(stats["workloads"]["categories"]["mixed"], 1)

    def test_nested_invocations(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prefix = Path("closed/Kingston/results/S/checkpointing/llama3-8b/run_1")
            names = []
            for stamp in ("20250701_010101", "20250701_010102"):
                rel = prefix / "checkpointing/llama3-8b" / stamp
                (root / rel).mkdir(parents=True)
                for filename, data in [
                    ("summary.json", {"num_accelerators": 8, "num_hosts": 2}),
                    ("checkpoint_metadata.json", {"verification": "CLOSED"}),
                ]:
                    (root / rel / filename).write_text(json.dumps(data))
                    names.append(str(rel / filename))
            names.append(str(prefix.parent / "results.json"))
            paths = discover_invocations(root, names)
            self.assertEqual(len(paths), 2)
            self.assertNotIn(root / prefix, paths)
            rows, workloads = audit(root, paths)
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(workloads), 1)
            self.assertEqual(workloads[0]["category"], "equal")

    def test_missing_and_duplicate_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = root / "closed/A/results/S/checkpointing/llama3-8b/t"
            p.mkdir(parents=True)
            (p / "summary.json").write_text('{"num_accelerators":8,"num_hosts":2}')
            self.assertEqual(audit(root)[0][0]["category"], "unknown")
            for name in ("a_metadata.json", "b_metadata.json"):
                (p / name).write_text('{"verification":"CLOSED"}')
            self.assertEqual(audit(root)[0][0]["category"], "unknown")
