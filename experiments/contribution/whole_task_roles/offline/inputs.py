"""Read-only files and provenance for the stage-four offline analysis."""

from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path


FORMAL = Path("outputs/round2_whole_task_roles/formal_v1")
REVISION = Path("outputs/round2_revision")
TASK8 = Path("outputs/paired_benchmark/task8_formal_v1")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


class Sources:
    def __init__(self):
        self.hashes = {}
        self.counts = Counter()

    def record(self,path,expected=None):
        path=Path(path)
        value=digest(path)
        if expected is not None and value!=expected:
            raise ValueError(f"Source changed: {path}")
        previous=self.hashes.setdefault(str(path),value)
        if previous!=value:
            raise ValueError(f"Source changed during analysis: {path}")
        return path

    def json(self,path,expected=None):
        return json.loads(self.record(path,expected).read_text())

    def csv(self,path,expected=None):
        with self.record(path,expected).open(newline="") as handle:
            return list(csv.DictReader(handle))

    def roles(self,package):
        root=FORMAL/package
        receipt=self.json(root/"independent_acceptance.json")
        manifest=self.json(root/"manifest.json",receipt["manifest_sha256"])
        assert receipt["passed"] and manifest["status"]=="complete"
        assert len(manifest["outputs"])=={"E1":180,"E2":180,"E3":600}[package]
        for key,sha in manifest["outputs"].items():
            with gzip.open(self.record(root/(key+".json.gz"),sha),"rt") as handle:
                case=json.load(handle)
            assert case["key"]==key
            yield case

    def phase_one(self,task):
        root=REVISION/(task+"_v1")
        m=self.json(root/"manifest.json")
        assert m["status"]=="complete" and not m["smoke"] and set(m["jobs"])==set(m["completed"])
        self.counts[task]=len(m["jobs"])
        return m, [self.json(root/(key+".json"),m["completed"][key]) for key in m["jobs"]]

    def task8(self):
        self.json(TASK8/"manifest.json")
        assert self.json(TASK8/"acceptance.json")["passed"]
        names=sorted(TASK8.glob("seed*"))
        assert len(names)==180
        for root in names:
            receipt=self.json(root/"completion.json")
            case=self.json(root/"case.json",receipt["case_sha256"])
            with self.record(root/"results.jsonl",receipt["result_sha256"]).open() as handle:
                rows=[json.loads(line) for line in handle]
            assert len(rows)==20
            yield root.name, case, {(r["method"],r["panel_budget"]):r for r in rows}, root
