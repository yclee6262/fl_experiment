"""Recover identifiable coefficient displacements and decode saved directional steps."""

import numpy as np

EPS = 1e-10


def feasible(point):
    return bool(np.isfinite(point).all() and np.max(np.abs(point)) <= 1)


def span_residual(matrix, point):
    solution = np.linalg.lstsq(matrix, point, rcond=None)[0]
    return float(np.max(np.abs(matrix @ solution - point)))


def coefficient_case(job, package):
    a = np.asarray(job["anchors"]).T
    x = np.asarray(job["endpoint"])
    x0 = np.asarray(job["original_start"]["represented"])
    start = np.asarray(job["original_start"]["coefficients"])
    u, sv, vt = np.linalg.svd(a, full_matrices=True)
    # Always report the numerical rank used by the original geometry check separately.
    rank = int(np.linalg.matrix_rank(a))
    resolved = int((sv > EPS * sv[0]).sum()) if len(sv) and sv[0] else 0
    residual = span_residual(a, x)
    beta = vt[:resolved].T @ ((u[:, :resolved].T @ x) / sv[:resolved])
    beta_residual = float(np.max(np.abs(a @ beta - x)))
    branch = (next(b for b in job["dual"] if b["method"] == "coefficient")
              if package == "E3" else job["replay"])
    assert any(e.get("X") == job["endpoint"] and e["counted"] and e.get("loss") is not None
               for e in branch["events"])
    recovery = ("identified" if resolved == len(start) and beta_residual <= EPS
                else "nonunique" if rank < len(start) and residual <= EPS
                else "ill_conditioned_or_mismatch")
    if recovery == "nonunique":
        offset = vt[rank]
        null_error = float(np.max(np.abs(a @ offset)))
        shifted_betas = beta + offset
        max_person_change = float(np.linalg.norm(a.T * offset[:, None], axis=1).max())
    else:
        shifted_betas = None
        null_error = max_person_change = None
    arms = []
    for i, owner in enumerate(job["roster"]):
        displacement = a[:, i] * (beta[i] - start[i])
        alt = x - displacement
        reduced = np.delete(a, i, axis=1)
        retained = span_residual(reduced, alt)
        row = dict(owner=owner, displacement=displacement.tolist(), point=alt.tolist(),
                   box_valid=feasible(alt), reduced_span_residual=retained, reduced_span_valid=retained <= EPS,
                   shifted_point=None if shifted_betas is None else (alt-a[:, i]*(shifted_betas[i]-beta[i])).tolist())
        arms.append(row)
    return dict(package=package, key=job["key"], dimension=job["dimension"], K=len(start), rank=rank,
                stable_rank=resolved, recovery=recovery, min_singular=float(sv[-1]), span_residual=residual,
                start_residual=float(np.max(np.abs(a @ start-x0))), recovered_residual=beta_residual,
                x0=x0.tolist(), delivery=x.tolist(), initial_beta=start.tolist(), endpoint_beta=beta.tolist(),
                lower_null_error=null_error, max_person_shift=max_person_change,
                total_displacement_error=float(np.max(np.abs(sum(np.asarray(r["displacement"]) for r in arms)-(x-x0)))),
                arms=arms)


def bounded(point, unit, request):
    limit = float(request)
    for x, d in zip(point, unit):
        if d > 0:
            limit = min(limit, (1-x)/d)
        elif d < 0:
            limit = min(limit, (-1-x)/d)
    return max(0., limit)


def components(anchors, weights, x, fx, mode, loss_at):
    terms = np.zeros_like(anchors)
    for i, a in enumerate(anchors):
        delta = a-x
        length = np.linalg.norm(delta)
        if length < 1e-8:
            continue
        unit = delta/length
        step = length if mode == "secant" else bounded(x, unit, 1e-4)
        if step <= 1e-12:
            continue
        probe = a if mode == "secant" else x+step*unit
        value = loss_at(probe) if mode == "dynamic" else loss_at(a)
        terms[i] = weights[i]*((value-fx)/step)*unit
    return terms


def vector_step(terms, x, y):
    g = terms.sum(axis=0)
    length = np.linalg.norm(g)
    movement = y-x
    if length <= 1e-8 or not np.linalg.norm(movement):
        raise ValueError("Missing accepted movement")
    part = -np.linalg.norm(movement)*terms/length
    residual = float(np.max(np.abs(part.sum(axis=0)-movement)))
    if residual > 1e-8:
        raise ValueError("Displacement reconstruction mismatch")
    projection = terms @ g / (g @ g)
    return part, projection, residual, float(length/np.linalg.norm(terms,axis=1).sum())


def match_terminal(atol, actual, expected):
    if np.max(np.abs(actual-expected)) > atol:
        raise ValueError("Saved ordered panel and state differ")


def decode_e3(job):
    """Validate logged events through last accepted update, with no objective calls."""
    branch = next(b for b in job["dual"] if b["method"] == "custom")
    events = iter(e for e in branch["events"] if e["counted"])
    anchors = np.asarray(job["anchors"])
    w = np.asarray(job["alpha"])
    w /= w.sum()
    states = np.asarray(branch["direction_states"])
    x = states[0]
    last = max(i for i in range(1,len(states)) if np.any(states[i]!=states[i-1]))
    mode, eta = "secant", .1
    result = []

    def observe(point):
        e = next(events)
        match_terminal(2e-12, np.asarray(e["X"]), np.asarray(point))
        if e["loss"] is None:
            raise ValueError("Saved counted panel has no finite loss")
        return e["loss"], e["panel_index"]

    def remember_anchor(point):
        return anchor_losses[point.tobytes()]

    observe(x)
    anchor_losses = {a.tobytes(): observe(a)[0] for a in anchors}
    fx, prev_panel = observe(x)
    for iteration, y in enumerate(states[1:last+1], 1):
        lookup = remember_anchor if mode == "secant" else lambda p: observe(p)[0]
        terms = components(anchors, w, x, fx, mode, lookup)
        g = terms.sum(axis=0)
        norm = np.linalg.norm(g)
        if norm <= 1e-8:
            raise ValueError("Unexpected gradient stop before saved accepted step")
        direction = -g/norm
        trial_eta = eta
        for attempt in range(10):
            z = x+bounded(x,direction,trial_eta)*direction
            fz, trial_panel = observe(z)
            if fz < fx:
                match_terminal(2e-12, z, y)
                terms_x, share, resid, cancel = vector_step(terms,x,y)
                result.append(dict(x0=x,x1=y,disp=terms_x,parts=share,residual=resid,cancel=cancel,
                                   mode=mode,eta=eta,eta_accepted=trial_eta,attempt=attempt+1,
                                   iteration=iteration,base_panel=prev_panel,accepted_panel=trial_panel,
                                   f0=fx,f1=fz))
                eta = min(.5,trial_eta*1.5)
                fx = fz
                break
            trial_eta /= 2
        else:
            if mode != "secant" or np.any(x!=y):
                raise ValueError("Unexpected terminal attempt")
            mode, eta = "dynamic", .5
        fcheck, prev_panel = observe(y)
        assert abs(fx-fcheck) <= 1e-12
        x = y
    match_terminal(EPS, x, np.asarray(job["endpoint"]))
    return result


def reconstruct_e1(job, audit):
    """Infer a unique vector only when all matching saved phase fits agree."""
    branch = job["replay"]
    x = np.asarray(job["original_start"]["supplied"])
    a = np.asarray(job["anchors"])
    w = np.asarray(job["alpha"])
    w /= w.sum()
    saved = {np.asarray(e["X"]).tobytes():e["loss"] for e in branch["events"]
             if e["counted"] and e.get("loss") is not None}
    seq = [np.asarray(v["X"]) for v in audit["accepted_states"]]
    output = []
    dynamic_only = False
    for y in seq:
        fx, fy = saved[x.tobytes()], saved[y.tobytes()]
        if not fy < fx:
            raise ValueError("Missing saved strict improvement")
        fits = []
        for mode in (("dynamic",) if dynamic_only else ("secant","dynamic")):
            try:
                h = components(a,w,x,fx,mode,lambda q:saved[q.tobytes()])
                v,p,r,c = vector_step(h,x,y)
                fits.append(dict(x0=x,x1=y,disp=v,parts=p,residual=r,cancel=c,
                                 f0=fx,f1=fy,mode=mode))
            except (KeyError,ValueError):
                continue
        if not fits or any(np.max(np.abs(f["disp"]-fits[0]["disp"]))>EPS for f in fits[1:]):
            raise ValueError("Missing or ambiguous vector decomposition")
        dynamic_only = all(v["mode"]=="dynamic" for v in fits)
        output.append(fits[0])
        x = y
    match_terminal(EPS, x, np.asarray(job["endpoint"]))
    return output
