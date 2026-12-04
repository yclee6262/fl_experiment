"""Exclusive, resumable output and frozen provenance for Round 2 experiments."""

from importlib import import_module
from itertools import islice
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time

import torch
import numpy as np
import scipy

from experiments.baselines.paired_benchmark.run import dump, sha


ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    dump(temp, value)
    temp.replace(path)


def one_thread():
    torch.set_num_threads(1)


def execute(output, protocol, task, jobs, worker, inputs, code, workers, resume, smoke):
    output = output.resolve()
    files = {protocol, Path(__file__), *code}
    for directory in (ROOT / "core", ROOT / "experiments/baselines/paired_benchmark",
                      ROOT / "experiments/alpha/methods", ROOT / "project_support"):
        files.update(directory.glob("*.py"))
    files.update((ROOT / "experiments/shared").glob("solver_policy*"))
    bindings = dict(
        task=task, smoke=smoke, jobs=[key for key, _ in jobs], protocol=read(protocol),
        protocol_sha256=sha(protocol),
        sources={str(path.resolve().relative_to(ROOT)): sha(path) for path in sorted(set(inputs))},
        code={str(path.resolve().relative_to(ROOT)): sha(path) for path in sorted(files)},
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__, torch=torch.__version__,
                         platform=platform.platform(), threads_per_process=1,
                         thread_environment={name: os.environ.get(name) for name in
                             ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "KMP_USE_SHM")}),
    )
    manifest_path = output / "manifest.json"
    if resume:
        manifest = read(manifest_path)
        if any(manifest[key] != value for key, value in bindings.items()):
            raise ValueError("Resume bindings differ from the original run")
    else:
        output.mkdir(parents=True, exist_ok=False)
        manifest = dict(**bindings, status="running", completed={}, processes=workers,
                        executable=sys.executable, arguments=sys.argv,
                        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
        atomic_json(manifest_path, manifest)
    pending = []
    for key, argument in jobs:
        path = output / f"{key}.json"
        if path.exists():
            record = read(path)
            if record["key"] != key or record["protocol_sha256"] != bindings["protocol_sha256"]:
                raise ValueError(f"Unexpected output binding for {key}")
            if key in manifest["completed"] and manifest["completed"][key] != sha(path):
                raise ValueError(f"Output checksum mismatch for {key}")
            manifest["completed"][key] = sha(path)
        else:
            pending.append((key, argument))
    manifest["status"] = "running"
    atomic_json(manifest_path, manifest)
    try:
        if workers == 1:
            one_thread()
            for key, argument in pending:
                save_result(output, bindings["protocol_sha256"], key, worker(argument))
                manifest["completed"][key] = sha(output / f"{key}.json")
                if len(manifest["completed"]) % 10 == 0:
                    atomic_json(manifest_path, manifest)
                    print(task, len(manifest["completed"]), "/", len(jobs), flush=True)
        elif pending:
            module = sys.modules["__main__"].__spec__.name if worker.__module__ == "__main__" else worker.__module__
            run_shards(output, pending, module, worker.__name__, workers, manifest)
        for name, checksum in (bindings["code"] | bindings["sources"]).items():
            if sha(ROOT / name) != checksum:
                raise ValueError(f"Frozen file changed during the run: {name}")
        manifest.update(status="complete", cases=len(jobs))
        manifest.pop("interruption", None)
    except BaseException as error:
        manifest.update(status="interrupted", interruption=repr(error))
        raise
    finally:
        atomic_json(manifest_path, manifest)



def save_result(output, protocol_hash, key, result):
    path = output / f"{key}.json"
    if path.exists():
        raise FileExistsError(path)
    atomic_json(path, dict(key=key, protocol_sha256=protocol_hash, **result))


def path_json(value):
    if isinstance(value, Path):
        return {"_round2_path": str(value)}
    raise TypeError(type(value).__name__)


def restore_path(value):
    return Path(value["_round2_path"]) if set(value) == {"_round2_path"} else value


def run_shards(output, pending, module, worker_name, workers, manifest):
    # Independent interpreter processes avoid shared-memory runtime requirements.
    attempt = len(list(output.glob("workers-*")))
    work = output / f"workers-{attempt}"
    work.mkdir()
    processes = []
    protocol_hash = manifest["protocol_sha256"]
    manifest_path = output / "manifest.json"
    try:
        for worker_index in range(min(len(pending), workers)):
            shard = work / f"shard-{worker_index}.json"
            shard.write_text(json.dumps(dict(jobs=list(islice(pending, worker_index, None, workers)),
                module=module, worker=worker_name, output=output, protocol=protocol_hash), default=path_json))
            with (work / f"shard-{worker_index}.log").open("w") as log:
                process = subprocess.Popen([sys.executable, "-m", __spec__.name, str(shard)], stdout=log, stderr=log)
            processes.append(process)
        while True:
            updated = False
            for key, _ in pending:
                path = output / f"{key}.json"
                if key not in manifest["completed"] and path.exists():
                    manifest["completed"][key] = sha(path)
                    updated = True
            if updated:
                atomic_json(manifest_path, manifest)
                print(manifest["task"], len(manifest["completed"]), "/", len(manifest["jobs"]), flush=True)
            codes = [p.poll() for p in processes]
            if any(code not in (0, None) for code in codes):
                raise RuntimeError(f"Worker failure; see {work}")
            if all(code == 0 for code in codes):
                if set(manifest["completed"]) != set(manifest["jobs"]):
                    raise RuntimeError("Some planned cases were not written")
                break
            time.sleep(1)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
            process.wait()


def worker_main(path):
    job = json.loads(Path(path).read_text(), object_hook=restore_path)
    worker = getattr(import_module(job["module"]), job["worker"])
    one_thread()
    for key, argument in job["jobs"]:
        save_result(job["output"], job["protocol"], key, worker(argument))
        print(key, "complete", flush=True)


def finish_search(server, method, budget, target, search):
    rows = search(server, method, budget)
    events = rows.pop("events")
    point = rows["X"]
    if point is not None:
        from experiments.baselines.nonzero_subspace.run import h
        x = np.array(point)
        if x.shape != (server.n_features,) or not np.isfinite(x).all() or max(abs(x)) > 1:
            raise ValueError("Infeasible recorded delivery")
        row = next(event for event in events if event.get("X") == point and event.get("loss") == rows["loss"])
        if not np.isclose(abs(np.asarray(row["predictions"]) - target) @ server.alphas,
                          rows["loss"], atol=1e-12, rtol=0):
            raise ValueError("Saved endpoint and operational loss differ")
        rows["truth_error"] = abs(h(point) - target)
    else:
        rows["truth_error"] = None
    if rows["panel_evaluations"] > budget or rows["model_queries"] != sum(e.get("model_queries", 0) for e in events):
        raise ValueError("Query accounting or hard budget mismatch")
    rows["events"] = events
    return rows


if __name__ == "__main__":
    worker_main(sys.argv[1])
