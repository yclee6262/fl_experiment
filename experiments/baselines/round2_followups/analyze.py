"""Summarize the frozen Round 2 outputs by paired source seed."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from experiments.contribution.settlement_policy.replay import digest, read


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def number(values):
    usable = [v for v in values if v is not None]
    return float(np.mean(usable)) if usable else None


def interval(values, spec, family):
    n = len(values)
    if not n:
        return (None,) * 4
    rng = np.random.default_rng(spec["seed"])
    scales = [0.025, 0.025 / family]
    sample = np.empty(spec["replicates"])
    for start in range(0, len(sample), 2000):
        end = min(start + 2000, len(sample))
        count = rng.multinomial(n, np.full(n, 1/n), size=end-start)
        sample[start:end] = count @ values / n
    return tuple(float(v) for tail in scales for v in np.quantile(sample, [tail, 1-tail]))


def comparison(rows, family, spec):
    differences = [r["delta"] for r in rows if r["delta"] is not None]
    l, u, bl, bu = interval(differences, spec, family)
    return dict(planned_n=len(rows),valid_n=len(differences),failures=len(rows)-len(differences),
                estimate=number(differences),ci_low=l,ci_high=u,adjusted_low=bl,adjusted_high=bu,
                method_mean=number(r["method_error"] for r in rows if r["delta"] is not None),
                baseline_mean=number(r["baseline_error"] for r in rows if r["delta"] is not None),
                method_queries=number(r["method_queries"] for r in rows),
                baseline_queries=number(r["baseline_queries"] for r in rows))


def paired(seed, real, base, **controls):
    a,b = real["truth_error"],base["truth_error"]
    return dict(seed=seed,**controls,method_error=a,baseline_error=b,delta=a-b if a is not None and b is not None else None,
                method_status=real["status"],baseline_status=base["status"],
                method_queries=real["model_queries"],baseline_queries=base["model_queries"])


def small_shifts(cases):
    contrasts, diagnostics = defaultdict(list), []
    for case in cases:
        for b in case["offsets"]:
            owner = case["ids"].index(b["owner_id"])
            gate_forward = sum(g["inverse"]["forward_samples"] for g in b["qualification"])
            gate_backward = sum(g["inverse"]["backward_steps"] for g in b["qualification"])
            gate_api = sum(g["inverse"]["X"] is not None for g in b["qualification"])
            for t in b["targets"]:
                rows = t["rows"]
                all_pass = all(b["qualified"])
                diagnostics.append(dict(seed=case["seed"],bias=b["bias"],target=t["target"],owner_id=b["owner_id"],
                    owner_blind_mse=b["mse"][owner],owner_mse_pass=b["qualification_mse_pass"][owner],
                    owner_both_pass=b["qualified"][owner],all_both_pass=all_pass,
                    owner_inverse_residual_t0=b["qualification"][owner]["residual"],
                    owner_task_residual=t["proposals"][owner]["residual"],
                    n_passing_both=sum(b["qualified"]),owner_alpha_q=rows["Q"]["alpha"][owner],
                    blind_requests_shared=b["blind_requests"] if t["target"] == -.5 else 0,
                    blind_samples_shared=b["blind_samples"] if t["target"] == -.5 else 0,
                    gate_api_calls_shared=gate_api if t["target"] == -.5 else 0,
                    gate_forward_shared=gate_forward if t["target"] == -.5 else 0,
                    gate_backward_shared=gate_backward if t["target"] == -.5 else 0,
                    task_inversion_api_diagnostic=sum(p["inverse"]["X"] is not None for p in t["proposals"]),
                    task_inversion_forward=sum(p["inverse"]["forward_samples"] for p in t["proposals"]),
                    task_inversion_backward=sum(p["inverse"]["backward_steps"] for p in t["proposals"])))
                contrasts[b["bias"],t["target"],"fixed_roster","Q-U"].append(paired(
                    case["seed"], rows["Q"], rows["U"], qualifies=all_pass))
                # Initialize this cell even if no case is eligible.
                eligible = contrasts[b["bias"],t["target"],"qualified_fixed_roster","Q-U"]
                if all_pass:
                    eligible.append(paired(case["seed"], rows["Q"], rows["U"], qualifies=True))
    groups = defaultdict(list)
    for row in diagnostics:
        groups[row["bias"],row["target"]].append(row)
    proportions = [dict(bias=b,target=t,n=len(rows), owner_passed_mse=sum(r["owner_mse_pass"] for r in rows),
                        owner_passed_both=sum(r["owner_both_pass"] for r in rows),
                        roster_passed_both=sum(r["all_both_pass"] for r in rows),
                        owner_mse_mean=number(r["owner_blind_mse"] for r in rows),
                        owner_alpha_q_mean=number(r["owner_alpha_q"] for r in rows),
                        qualified_alpha_q_mean=number(r["owner_alpha_q"] for r in rows if r["all_both_pass"]))
                   for (b,t),rows in sorted(groups.items())]
    return contrasts, diagnostics, proportions, ["bias","target","population","contrast"]


def benchmark(cases, kind, settings):
    contrasts, diagnostics = defaultdict(list), []
    for x in cases:
        rows = x["rows"]
        ids = x["selected_ids"]
        d,rho,seed = x["dimension"],x["rho"],x["seed"]
        base = dict(seed=seed,dimension=d,rho=rho,K=len(ids),linear_rank=x["linear_rank"],affine_rank=x["affine_rank"])
        if kind == "stage0_off":
            entries = [("off-on","best_of","on")]
            diagnostics.append(dict(**base, selected_marked=x["marked_selected"],
                same_members=set(ids)==set(x["source_selected_ids"]),
                same_order=ids==x["source_selected_ids"],
                preparation_off=x["preparation_payload_bytes"],preparation_on=x["on_preparation_payload_bytes"],
                combined_off_payload=x["preparation_payload_bytes"]+rows["best_of"]["transmitted_bytes"],
                combined_on_payload=rows["on"]["total_payload_bytes"],
                expected_identical=(rows["best_of"]["X"]==rows["on"]["X"]
                    and rows["best_of"]["model_queries"]==rows["on"]["model_queries"]) if ids==x["source_selected_ids"] else None))
        elif kind == "nonzero_full":
            entries = [(f"best_of-{other}","best_of",other) for other in settings["comparators"]]
            for method, row in rows.items():
                qualifies = method != "fedavg_all"
                diagnostics.append(dict(**base,method=method,same_members=set(ids)==set(x["source_selected_ids"]),
                    matched_retrained=x["matched_fedavg_retrained"],
                    MSE_gate_rejections=sum(q["reason"]=="failed_mse_threshold" for q in x["qualification"]),
                    inverse_gate_rejections=sum(q["reason"]=="failed_inverse_feasibility" for q in x["qualification"]),
                    delivery_status=row["status"],source=row.get("chosen_engine"),
                    qualification_api=x["host_requests"] if qualifies else 0,
                    search_queries=row["model_queries"],training_payload=row.get("training_communication_bytes",0),
                    preparation_payload=x["preparation_payload_bytes"] if qualifies else 0,
                    search_payload=row["transmitted_bytes"],total_payload=(x["preparation_payload_bytes"] if qualifies else 0)
                        +row["transmitted_bytes"]+row.get("training_communication_bytes",0)))
        elif kind == "d10_initializers":
            entries = [(f"{a}-U",a,"U") for a in ["Q","EU"]]
            for a,row in rows.items():
                branch = row.get("chosen_engine")
                rank = x["linear_rank"] if branch=="coefficient" else x["affine_rank"] if branch=="custom" else None
                diagnostics.append(dict(**base,method=a,solver=branch,actual_rank=rank,restricted=rank < d if rank is not None else None,
                    model_queries=row["model_queries"],max_alpha=max(row["alpha"]),ensemble_fallback=x["ensemble_audit"].get("fallback_reason"),
                    status=row["status"]))
        else:
            ref = f'{settings["reference"]:g}'
            entries = [(f"{step}-{ref}",step,ref) for step in rows if step != ref]
            for step, row in rows.items():
                diagnostics.append(dict(**base,eps=step,loss=row["loss"],error=row["truth_error"],
                    initial_loss=row["initial_loss"],objective_drop=row["objective_drop"],
                    initial_distance=row["initial_distance"],status=row["status"],optimizer_success=row["optimizer_success"],
                    queries=row["model_queries"],panels=row["panel_evaluations"],stop=row["stop_reason"],
                    matches_frozen_eps=row.get("matched_frozen_eps")))
        for label, method, control in entries:
            contrasts[d,rho,label].append(paired(seed, rows[method],rows[control]))
    return contrasts, diagnostics, [], ["dimension","rho","contrast"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source, out = args.source, args.output_dir
    manifest = read(source/"manifest.json")
    if manifest["status"] != "complete" or manifest["smoke"] or set(manifest["jobs"]) != set(manifest["completed"]):
        raise ValueError("Analysis requires a complete formal run")
    cases = []
    for name in manifest["jobs"]:
        p = source/f"{name}.json"
        if digest(p) != manifest["completed"][name]:
            raise ValueError(f"Output case mismatch: {name}")
        cases.append(read(p))
    protocol, kind = manifest["protocol"], manifest["task"]
    if kind == "small_shifts":
        contrasts,diagnostics,props,keys = small_shifts(cases)
        family = protocol["analysis"]["family_size_per_population"]
        stats = protocol["analysis"]
    else:
        contrasts,diagnostics,props,keys = benchmark(cases,kind,protocol[kind])
        family = protocol[kind]["family"]
        stats = protocol["analysis"]
    result, raw = [], []
    for cell, rows in sorted(contrasts.items()):
        fixed = dict(zip(keys,cell))
        result.append(dict(**fixed,**comparison(rows,family,stats)))
        raw.extend(dict(**fixed,**row) for row in rows)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"comparisons.csv",result)
    write(out/"pairs.csv",raw)
    write(out/"diagnostics.csv",diagnostics)
    if props:
        write(out/"qualification.csv",props)
    import json
    (out/"acceptance.json").write_text(json.dumps(dict(status="complete", source_manifest_sha256=digest(source/"manifest.json"),
        code_sha256=digest(Path(__file__)), cases=len(cases), comparisons=len(result),
        failed_pairs=sum(r["failures"] for r in result), new_model_queries=0,
        results_sha256={p.name:digest(p) for p in out.glob("*.csv")}), indent=2)+"\n")
    print(kind,len(cases),len(result))


if __name__ == "__main__":
    main()
