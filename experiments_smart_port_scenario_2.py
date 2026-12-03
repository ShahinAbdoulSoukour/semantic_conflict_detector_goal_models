"""
SimPy-driven experiments for the federated smart-port model.

What we measure
---------------
For each scenario we score THREE conflict detectors against the ground truth:
surface: RESOURCE conflict only (total demand > capacity). The cheap, observable detector.
projection: SEMANTIC conflict by SAT, on a COARSENED projection of each goal.
             The disclosure level controls how much of each goal is revealed.
oracle: SEMANTIC conflict by SAT, on the FULL goal. Upper bound (ground truth).

The GROUND TRUTH is the oracle. We score surface and projection against it, per resource, giving:
TP: predicted conflict AND truly conflict. Surface says conflict (True) and semantic says conflict (True).
FP: predicted conflict AND truly NOT conflict. Surface says conflict, but semantic says no conflict --> surface alarm is false.
FN: not predicted AND truly conflict (a miss). Surface says no conflict, but semantic says conflict --> latent conflict missed.
TN: not predicted AND truly not conflict. Both agree no conflict.
Metrics derived: TPR (recall) = TP/(TP+FN), FPR = FP/(FP+TN), F1.

Disclosure ladder (3 levels, matching the smart-port walk-through)
------------------------------------------------------------------
'none': the goal is not disclosed at all (the detector is blind to it).
'coarse': exclusivity and latency are disclosed, freshness bound is HIDDEN.
'full': everything is disclosed (oracle-equivalent).

Goal phase ('normal' / 'emergency')
-----------------------------------
Each goal has a phase. Emergency-only goals are inactive during normal phase and active during emergency.

Research questions answered
---------------------------
RQ2: Detection quality across conditions (scarcity sweep) --> plot_rq2_*
RQ3: Robustness as the federation scales (n_orgs sweep) --> plot_rq3_*
        exp_timing --> results/scenario2_timing.csv
RQ4: Privacy / coordination trade-off (disclosure ladder) --> plot_rq4_*
        exp_false_negative_analysis --> results/scenario2_false_negatives.csv

Printable end-to-end demo on one concrete federation:
- simulation_demo: SimPy trace, per-tick per-resource confusion-cell labels
- visibility_demo: summary table --> per-resource label across the three
                   disclosure levels (mirrors the smart-port evaluation)
"""

import random
import time
import csv
import os
import simpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from z3 import Solver, Int, Real, sat



# Timing instrumentation for the rebuttal evaluation
# ---------------------------------------------------------------------------
TIMING = {"z3_checks": [], "projection_calls": [], "oracle_calls": []}

def reset_timing():
    for key in TIMING:
        TIMING[key].clear()

def summarize_times(values):
    if not values:
        return {"count": 0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    values_ms = sorted(v * 1000.0 for v in values)
    n = len(values_ms)
    mean = sum(values_ms) / n
    median = values_ms[n // 2] if n % 2 else (values_ms[n // 2 - 1] + values_ms[n // 2]) / 2.0
    p95 = values_ms[min(n - 1, max(0, int(0.95 * n) - 1))]
    return {"count": n, "mean_ms": mean, "median_ms": median, "p95_ms": p95, "max_ms": values_ms[-1]}


# Shared physics
# ---------------------------------------------------------------------------
BASE_LATENCY      = 1.0
LATENCY_PER_USER  = 1.0
BASE_STALENESS    = 5.0
STALENESS_REALLOC = 6.0


#  Randomized organisation generator (with goal phase)
# ===========================================================================
def goal_generator(org, name, resources, overlap, rng):
    """
    This function (a randomized version) creates a single leaf goal dictionary with randomly sampled attributes.
    This is used for generating synthetic data or for stochastic simulations where goal properties vary.
    Each goal consumes a specific resource, with various constraints and behaviors.

    :param org: Organization name.
    :param name: Goal name.
    :param resources: List of available resource names
    :param overlap: String "Low", "Medium", or "High" --> biases resource selection to create more or less sharing.
    :param rng: Random number generator. Used for reproducibility.
    """
    if overlap == "Low":
        weights = [1.0] * len(resources)
    elif overlap == "Medium":
        weights = [3.0 if i < len(resources)//2 else 1.0 for i in range(len(resources))]
    else:   # High
        weights = [5.0 if i < max(1, len(resources)//3) else 1.0 for i in range(len(resources))]
    return dict(
        org=org, # organization
        name=name, # goal name
        resource=rng.choices(resources, weights=weights, k=1)[0], # The selected resource identifier
        demand=rng.uniform(0.2, 1.0), # Random float between 0.2 and 1.0, intensity or amount of resource needed
        exclusive=(rng.random() < 0.18), # Boolean, True with 18% probability, if True, the goal requires exclusive access to the resource
        max_latency=(rng.choice([2.0, 3.0, 4.0]) if rng.random() < 0.45 else None), # Either None (55% chance) or one of [2.0, 3.0, 4.0] (45% chance), maximum allowed response time
        max_staleness=(rng.choice([10.0, 15.0, 20.0]) if rng.random() < 0.30 else None), # Either None (70% chance) or one of [10.0, 15.0, 20.0] (30% chance), maximum allowed age of data / state
        degrades_freshness=(rng.random() < 0.10), # Boolean, True with 10% probability, indicates whether the goal gradually tolerates stale information
        # ~30% of goals only fire during emergencies (e.g. fire response):
        phase=("emergency" if rng.random() < 0.30 else "normal"), # goal status
    )


def goal_model_generator(org, goals_per_org, resources, overlap, rng):
    """
    This function creates a list of goals for a single organization by repeatedly calling goal_generator.

    :param org: Organization name.
    :param goals_per_org: Number of leaf goals to generate for this organization.
    :param resources: List of available resource names (passed to goal_generator).
    :param overlap: "Low", "Medium", or "High" –-> biases resource selection to control contention.
    :param rng: Random number generator (for reproducible randomness).
    """
    return [goal_generator(org, f"g{k}", resources, overlap, rng)
            for k in range(goals_per_org)]


def organization_generator(n_orgs, goals_per_org, n_resources, overlap, seed):
    """
    This function creates a complete synthetic dataset for a simulation: a list of organizations,
    each with a set of goals, plus a shared pool of resources.
    """
    rng = random.Random(seed) # Creates a local, seedable generator.
    resources = [f"r{j}" for j in range(n_resources)] # Resource list.

    # Generate organization: a list comprehension builds one dictionary per organization (i from 0 to n_orgs-1)
    orgs = [dict(name=f"o{i}",
                 goals=goal_model_generator(f"o{i}", goals_per_org, resources, overlap, rng))
            for i in range(n_orgs)]
    return orgs, resources


def active_goals(orgs, phase):
    """
    This function returns all goals across multiple organizations that are active in a given operational phase (normal or emergency).

    :param orgs: List of organization names.
    :param phase: "emergency" or "normal".
    """
    out = []
    for o in orgs:
        for g in o["goals"]:
            if g["phase"] == "normal" or phase == "emergency":
                out.append(g)
    return out


def interactions(org, other, resources):
    """
    This function interactions identifies coupling points between two organizations based on their active goals
    sharing the same resource.

    :param org: Organization dictionary containing a key "goals" (list of goal dictionaries).
    :param other: Another organization dictionary with the same structure.
    :param resources: A list or set of resource names to consider (scope filter).
    """
    out = []
    for g in org["goals"]:
        for h in other["goals"]:
            if g["resource"] == h["resource"] and g["resource"] in resources:
                out.append((g["resource"], g, h))
    # A list of tuples (resource, goal_from_org, goal_from_other) for every pair of goals that share a resource present in resources.
    return out


def all_interactions(orgs, resources):
    """
    This function computes every pairwise coupling across a list of organizations,
    returning all shared‑resource interactions between distinct organization pairs.
    --> Every interaction across every pair of organizations.

    :param orgs: List of organization dictionaries, each containing a "goals" list.
    :param resources: A list or set of resource names to consider.
    """
    out = []
    for i in range(len(orgs)):
        for j in range(i + 1, len(orgs)):
            # For each pair, calls interactions(orgs[i], orgs[j], resources) which returns
            # a list of (resource, goal_from_i, goal_from_j) tuples where the two organizations have active goals
            # sharing a resource in scope.
            out += interactions(orgs[i], orgs[j], resources)
    # A single list of all interaction tuples across all distinct organization pairs.
    return out


def goals_on_resource(inter):
    """
    This function groups unique goals by the resource they use, based on a list of interaction tuples.

    :param inter: A list of tuples as returned by interactions or all_interactions: (resource, goal_from_org_i, goal_from_org_j)
    """
    groups = {}
    for r, g_a, g_b in inter: # Iterate over each interaction tuple (r, g_a, g_b) in inter
        for g in (g_a, g_b): # For each of the two goals g_a and g_b
            # To ensure there is a sub‑dictionary keyed by resource r
            # Store the goal under a composite key (g["org"], g["name"]) to ensure uniqueness
            # (a goal from a specific organization with a specific name is stored only once per resource).
            groups.setdefault(r, {})[(g["org"], g["name"])] = g
    return {r: list(gmap.values()) for r, gmap in groups.items()} # Convert the inner dictionaries to lists


def by_resource(goals, resources):
    """
    The function groups a list of goals by the resource they require.

    :param goals: A list of goal dictionaries, each expected to have a "resource" key (string).
    :param resources: A list (or iterable) of resource names that should be considered as valid keys in the output. Used to pre‑initialize the result dictionary.
    """
    groups = {r: [] for r in resources}
    for g in goals:
        groups[g["resource"]].append(g)
    return groups


# ===========================================================================
#  Goal projection -- the disclosure ladder (3 levels, like the walk-through)
# ===========================================================================

def goal_projection(g, level):
    """
    The function returns a privacy‑filtered view of a goal dictionary, depending on the disclosure level.
    It is used to hide certain sensitive attributes (like freshness bounds) from other organizations
    or the federation, while keeping observable infrastructure flags visible.

    It returns the FRAGMENT of a goal that the federation is allowed to see at a
    given disclosure level. The freshness side-effect (degrades_freshness) is
    an OBSERVABLE infrastructure flag, so it is never hidden by the projection.
        'full'   : disclose everything (oracle-equivalent).
        'coarse' : disclose exclusivity and latency; HIDE the freshness bound.
        'none'   : disclose nothing (the detector is blind to this goal).

    :param g: Goal dictionary with "goals" and "resources" keys --> typically a leaf goal
    :param level: Disclosure level ("full", "coarse", "none").
    """
    if level == "none":
        return None
    if level == "coarse":
        return dict(g, max_staleness=None)   # hide freshness bound
    if level == "full":
        return g
    raise ValueError(f"unknown disclosure level: {level!r}")


DISCLOSURE_LEVELS = ("none", "coarse", "full")


# ===========================================================================
#  The three detectors (one SAT core, three "visibility" settings)
# ===========================================================================

def _sat_conflict(goals_on_r):
    """
    This function determines whether a set of goals competing for the same resource have jointly satisfiable requirements using an SMT (SAT modulo theories) solver (Z3).
    If the requirements are unsatisfiable (unsat), it returns True – indicating a semantic conflict.
    --> SAT: are these goals' requirements jointly satisfiable on one resource?

    :param goals_on_r: A list of goal dictionaries that all require the same resource.
                       Each goal may contain fields: exclusive (bool), max_latency (float or None), max_staleness (float or None),
                       degrades_freshness (bool).
    """
    if len(goals_on_r) < 2:
        return False

    # Check for freshness degradation
    realloc = any(g["degrades_freshness"] for g in goals_on_r)

    # Initialize Z3 solver and variables.
    s = Solver()
    nshare = Int("nshare") # Number of goals sharing the resource.
    latency = Real("latency") # Expected response time of the resource.
    staleness = Real("staleness") # Expected age of data provided by the resource.

    # Add global resource equations.
    s.add(nshare == len(goals_on_r))
    s.add(latency == BASE_LATENCY + LATENCY_PER_USER * nshare)
    s.add(staleness == BASE_STALENESS * (STALENESS_REALLOC if realloc else 1.0))

    # Add per‑goal constraints.
    for g in goals_on_r:
        if g.get("exclusive"):
            s.add(nshare == 1)
        if g.get("max_latency") is not None:
            s.add(latency <= g["max_latency"])
        if g.get("max_staleness") is not None:
            s.add(staleness <= g["max_staleness"])

    # Check satisfiability and measure only the Z3 solver call.
    # If Z3 finds a model (sat), requirements are compatible --> no conflict --> return False.
    # If unsat (or unknown), a conflict exists --> return True.
    t0 = time.perf_counter()
    result = s.check()
    TIMING["z3_checks"].append(time.perf_counter() - t0)
    return result != sat


def detect_surface(goals_on_r, capacity):
    """
    This function implements the operational (surface) conflict detector:
    it checks whether the total demand of a set of goals exceeds the resource’s capacity.
    --> Operational contention: total demand exceeds capacity.

    :param goals_on_r: A list of goal dictionaries, each containing a "demand" key (float/int).
    :param capacity: Total available capacity of the resource (number).
    """
    if len(goals_on_r) < 2:
        return False
    # Sum the demands of all goals and compare to capacity.
    # Return True if total demand exceeds capacity, else False.
    return sum(g["demand"] for g in goals_on_r) > capacity


def detect_projection(goals_on_r, level):
    """
    This function runs the semantic (SAT‑based) conflict detector on a privacy‑filtered view of a set of goals sharing a resource.

    :param goals_on_r: A list of goal dictionaries (all requiring the same resource).
    :param level: Privacy disclosure level: "full", "coarse", or "none" (passed to goal_projection)
    """
    # Time the WHOLE detection call: projecting the goals is part of the work
    # the middleware performs per resource, so it belongs inside the timer.
    t0 = time.perf_counter()
    views = [goal_projection(g, level) for g in goals_on_r] # Project each goal
    views = [v for v in views if v is not None] # Remove hidden goals (goals that return None are excluded from the semantic analysis)
    # Run SAT conflict detection
    # True –-> the projected goals have a semantic conflict (unsatisfiable).
    # False –-> either no conflict, or insufficient information (less than 2 projected goals, or no goals left after projection).
    result = _sat_conflict(views)
    TIMING["projection_calls"].append(time.perf_counter() - t0)
    return result


def detect_oracle(goals_on_r):
    """
    This function provides the semantic ground truth for a set of goals sharing a resource,
    using the full (unprojected) goal information.

    :param goals_on_r: A list of goal dictionaries (all requiring the same resource). Each goal may contain fields like exclusive, max_latency, max_staleness, degrades_freshness, etc.
    """
    t0 = time.perf_counter()
    result = _sat_conflict(goals_on_r)
    TIMING["oracle_calls"].append(time.perf_counter() - t0)
    return result


# --- Confusion-matrix label for a resource ---------------------------------
def label_cell(op, sem):
    """
    This function maps the operational (surface) and semantic (oracle) conflict verdicts
    for a resource to a confusion matrix label.

    Given the OPERATIONAL (surface) verdict and the SEMANTIC (oracle) verdict
    on the SAME resource, return the confusion-matrix cell label, using
    SURFACE as the predictor and SEMANTIC as the ground truth:
    TP: surface alarm, semantic conflict (both agree)
    FP: surface alarm, NO semantic conflict (false alarm)
    FN: NO surface alarm, semantic conflict (latent conflict)
    TN: NO surface alarm, NO semantic conflict (all clear)

    :param op: boolean: operational verdict (True = surface alarm, demand > capacity; False = no alarm).
    :param sem: boolean: semantic verdict (True = real conflict, requirements unsatisfiable; False = no real conflict).
    """
    if op and sem: return "TP" # True Positive --> surface correctly detects a real conflict.
    if op and not sem: return "FP" # False Positive --> surface alarms but no real conflict (false alarm).
    if not op and sem: return "FN" # False Negative --> surface misses a real conflict (latent conflict).
    return "TN" # True Negative --> surface correctly stays silent when no conflict.


# Plain‑language explanations for each of the four confusion‑matrix labels used in the conflict detection evaluation.
LABEL_NOTES = {
    "TP": "Both detectors agree -- demand exceeds capacity AND the goals' "
          "requirements are unsatisfiable. A real conflict.",
    "FP": "SURFACE FALSE ALARM -- demand exceeds capacity, BUT the goals' "
          "requirements are jointly satisfiable; both goals remain "
          "achievable under degraded throughput. No semantic conflict.",
    "FN": "SURFACE MISS (LATENT conflict) -- from load alone everything "
          "looks green, but the goals' assumptions are jointly "
          "unsatisfiable. Only the semantic/SAT view catches it.",
    "TN": "Nothing to flag.",
}


def explain(goals_on_r, capacity=None):
    """
    The function generates a plain‑language explanation for why a set of goals sharing the same resource is in conflict,
    combining both operational (demand vs capacity) and semantic (latency, staleness, exclusivity) violations.

    :param goals_on_r: A list of goal dictionaries (all requiring the same resource).
    :param capacity: Optional resource capacity. If provided and the total demand exceeds it, an operational reason is added.
    """
    # Compute resource performance model.
    n = len(goals_on_r)
    realloc = any(g.get("degrades_freshness") for g in goals_on_r)
    latency   = BASE_LATENCY + LATENCY_PER_USER * n
    staleness = BASE_STALENESS * (STALENESS_REALLOC if realloc else 1.0)
    total_demand = sum(g["demand"] for g in goals_on_r)
    why = []
    # Check operational violation.
    if capacity is not None and total_demand > capacity:
        why.append(f"combined demand {total_demand:.2f} exceeds capacity {capacity:.2f}")
    # Check per‑goal semantic violations.
    for g in goals_on_r:
        if g.get("exclusive") and n > 1:
            why.append(f"{g['org']}.{g['name']} needs exclusive access but {n} goals share it")
        if g.get("max_latency") is not None and latency > g["max_latency"]:
            why.append(f"{g['org']}.{g['name']} needs latency<={g['max_latency']} but {n} users make it {latency:.0f}")
        if g.get("max_staleness") is not None and staleness > g["max_staleness"]:
            why.append(f"{g['org']}.{g['name']} needs data<={g['max_staleness']}min but reallocation made it {staleness:.0f}min old")
    # Return joined string (all reasons separated by "; ").
    # If no reason found (should not happen if a conflict exists), returns:
    # "(no obvious single cause; the requirements clash jointly)".
    return "; ".join(why) if why else "(no obvious single cause; the requirements clash jointly)"


# ====================================================
#  Score one snapshot: confusion counts per condition
# ====================================================

def score_snapshot(goals, resources, capacity, disclosure="coarse"):
    """
    The function evaluates two conflict detectors (surface and projection) on a set of goals across multiple resources,
    returning confusion counts (TP, FP, FN, TN) for each detector, along with the ground truth per resource.

    :param goals: A list of goal dictionaries (active goals across the federation). Each goal must have a "resource" key to be grouped.
    :param resources: A list of resource names to consider (scope). Used to initialize grouping.
    :param capacity: A dictionary mapping resource name --> total capacity (number). Used by the surface detector.
    :param disclosure: string, default "coarse". Privacy level passed to detect_projection (e.g., "full", "coarse", "none").
    """
    # Group goals by resource
    groups = by_resource(goals, resources)
    # Initialize output counters
    out = {"surface": dict(tp=0, fp=0, fn=0, tn=0),
           "projection": dict(tp=0, fp=0, fn=0, tn=0)}
    truth_per_resource = {}

    for r, gs in groups.items():
        # Compute ground truth (oracle): truth = detect_oracle(gs) –-> semantic conflict on the full (unprojected) goals.
        truth = detect_oracle(gs)
        truth_per_resource[r] = truth
        # For each detector (cond, pred):
        # "surface" --> predictor = detect_surface(gs, capacity[r]) (operational conflict: demand > capacity).
        # "projection" --> predictor = detect_projection(gs, disclosure) (semantic conflict on projected goals under the given disclosure level).
        for cond, pred in (("surface", detect_surface(gs, capacity)),
                           ("projection", detect_projection(gs, disclosure))):
            # Compare pred with truth and increment the appropriate counter in out[cond].
            if pred and truth: out[cond]["tp"] += 1
            elif pred and not truth: out[cond]["fp"] += 1
            elif not pred and truth: out[cond]["fn"] += 1
            else: out[cond]["tn"] += 1
    # Return a tuple (out, truth_per_resource).
    # out: a dictionary with keys "surface" and "projection". Each maps to a dict with integer counts: {"tp": int, "fp": int, "fn": int, "tn": int}.
    # truth_per_resource: a dictionary mapping each resource name to its ground truth semantic conflict boolean (True = conflict, False = no conflict).
    return out, truth_per_resource


def metrics(c):
    """
    The function computes standard evaluation metrics from a confusion matrix summary
    (counts of true positives, false positives, false negatives, true negatives).
    """
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1  = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(tpr=tpr, fpr=fpr, f1=f1)



# ===========================================================================
#  Experiments (each builds towards one RQ)
# ===========================================================================

def merge(a, b):
    """
    The function adds the integer values from dictionary b into dictionary a in place.

    :param a: A dictionary where values are numbers (typically int or float), representing running totals.
    :param b: Another dictionary with the same keys, whose values will be added to those in a.
    """
    for k in a: a[k] += b[k]


def aggregate(rows_per_cond):
    """
    The function computes aggregated metrics from a list of confusion‑matrix dictionaries (each containing tp, fp, fn, tn counts).

    :param rows_per_cond: A list of dictionaries, each with integer keys "tp", "fp", "fn", "tn".
                          These typically come from multiple invocations of score_snapshot
                          (e.g., over time steps or different simulation runs).
    """
    total = dict(tp=0, fp=0, fn=0, tn=0) # Initialize a total accumulator.
    for r in rows_per_cond: # Sum all dictionaries.
        merge(total, r)
    return metrics(total) # Compute and return metrics.


def exp_scarcity_sweep(seeds, scarcities):
    """
    The function runs an experiment to evaluate how resource scarcity affects the performance of two conflict detectors (surface and projection) compared to an oracle.
    It corresponds to research question RQ2 (detection quality vs scarcity).

    :param seeds: A list of integer random seeds for reproducibility.
    :param scarcities: A list of scarcity factors (floats). For each scarcity sc, the resource capacity is set to 2.0 / sc (higher scarcity --> lower capacity).
    """
    print("\n=== RQ2: scarcity sweep ===")

    # Initialize results storage.
    results = {sc: {"surface": [], "projection": [], "oracle": []} for sc in scarcities}
    # Loop over scarcities.
    for sc in scarcities:
        capacity = 2.0 / sc
        for seed in seeds:
            orgs, resources = organization_generator(4, 6, 6, "Medium", seed)
            goals = active_goals(orgs, phase="normal") # Phase fixed here.
            # Score the snapshot
            counts, _ = score_snapshot(goals, resources, capacity, "coarse")
            # Store surface and projection counts for this seed.
            results[sc]["surface"].append(counts["surface"])
            results[sc]["projection"].append(counts["projection"])
            # Construct oracle counts
            # Oracle is perfect by construction (it IS the ground truth).
            results[sc]["oracle"].append(dict(
                tp=counts["projection"]["tp"] + counts["projection"]["fn"],
                fp=0,
                fn=0,
                tn=counts["projection"]["tn"] + counts["projection"]["fp"]))

    summary = []
    # Aggregate and compute metrics.
    for sc in scarcities:
        row = dict(scarcity=sc)
        for cond in ("surface", "projection", "oracle"):
            m = aggregate(results[sc][cond])
            row[cond] = m
        summary.append(row)
        # Print summary.
        print(f"sc={sc:.1f}  "
              f"surface F1={row['surface']['f1']:.2f}  "
              f"projection F1={row['projection']['f1']:.2f}  "
              f"oracle F1={row['oracle']['f1']:.2f}")

    return summary


def exp_scale_sweep(seeds, n_orgs_list):
    """
    The function runs an experiment to evaluate how the federation size (number of organizations)
    affects conflict detection performance for the surface and projection detectors.
    This addresses RQ3 (federation size); the execution-cost half of RQ3
    is measured by exp_timing.

    :param seeds: A list of integer random seeds (for reproducibility).
    :param n_orgs_list: A list of federation sizes (number of organizations) to test.
    """
    print("\n=== RQ3: scale sweep ===")
    # Results maps each organization count n to lists for "surface" and "projection",
    # which will hold confusion‑matrix dictionaries across seeds.
    results = {n: {"surface": [], "projection": []} for n in n_orgs_list}

    for n in n_orgs_list:
        for seed in seeds:
            # Generate random organizations.
            orgs, resources = organization_generator(n, 6, 6, "Medium", seed)
            # Extract active goals.
            goals = active_goals(orgs, "normal")
            # Score the snapshot.
            counts, _ = score_snapshot(goals, resources, capacity=2.0, disclosure="coarse")
            # Store the counts for n in results under the appropriate detector.
            results[n]["surface"].append(counts["surface"])
            results[n]["projection"].append(counts["projection"])

    # Aggregate and compute metrics
    summary = []
    for n in n_orgs_list:
        row = dict(n=n,
                   surface=aggregate(results[n]["surface"]),
                   projection=aggregate(results[n]["projection"]))
        summary.append(row)
        # Print a table row for each n with F1 scores for both detectors.
        print(f"n={n:2d}  surface F1={row['surface']['f1']:.2f}  "
              f"projection F1={row['projection']['f1']:.2f}")

    # Return summary: a list of dictionaries,
    # each containing {"n": n, "surface": metrics_dict, "projection": metrics_dict}.
    return summary



def exp_disclosure(seeds, levels=DISCLOSURE_LEVELS):
    """
    The function runs an experiment to evaluate the privacy/coordination trade‑off across different
    disclosure levels ("full", "coarse", "none").
    This corresponds to RQ4.

    :param seeds: A list of integer random seeds (for reproducibility).
    :param levels: A list of disclosure level strings (default DISCLOSURE_LEVELS, presumably ["full", "coarse", "none"]).
    """
    print("\n=== RQ4: disclosure level sweep ===")
    results = {lv: [] for lv in levels}

    # Loop over random seeds.
    for seed in seeds:
        # Generate random organizations.
        orgs, resources = organization_generator(4, 6, 6, "Medium", seed)
        # Extract active goals.
        goals = active_goals(orgs, "normal")
        # Loop over disclosure levels.
        for lv in levels:
            # Score the snapshot.
            counts, _ = score_snapshot(goals, resources, capacity=2.0, disclosure=lv)
            # Append the projection counts to results[lv].
            results[lv].append(counts["projection"])

    # Aggregate and compute metrics.
    summary = []
    for lv in levels:
        m = aggregate(results[lv])
        summary.append(dict(level=lv, **m))
        print(f"disclosure={lv:6s}  TPR={m['tpr']:.2f}  FPR={m['fpr']:.2f}  F1={m['f1']:.2f}")

    # Return the summary list
    return summary


# ==============================
# Timing / overhead evaluation
# ==============================

def exp_timing(seeds, n_orgs_list, disclosure_levels=("full", "coarse", "none"),
               goals_per_org=6, n_resources=6, overlap="Medium",
               csv_path="results/scenario2_timing.csv"):
    """
    RQ3 (execution cost): measure Z3, projection, and oracle latency.
    The three timers are nested; see the module docstring before summing them.
    """
    print("\n=== RQ3: timing / SMT overhead evaluation ===")
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    rows = []
    for n_orgs in n_orgs_list:
        for level in disclosure_levels:
            # Warm up Z3/Python once; do not include one-time initialization.
            warm_orgs, warm_resources = organization_generator(n_orgs, goals_per_org, n_resources, overlap, 0)
            warm_goals = active_goals(warm_orgs, "normal")
            for r in warm_resources:
                gs = [g for g in warm_goals if g["resource"] == r]
                if len(gs) >= 2:
                    detect_projection(gs, level)
                    detect_oracle(gs)
            reset_timing()
            for seed in seeds:
                orgs, resources = organization_generator(n_orgs, goals_per_org, n_resources, overlap, seed)
                goals = active_goals(orgs, "normal")
                groups = by_resource(goals, resources)
                for r in resources:
                    gs = groups[r]
                    if len(gs) >= 2:
                        detect_projection(gs, level)
                        detect_oracle(gs)
            z = summarize_times(TIMING["z3_checks"])
            p = summarize_times(TIMING["projection_calls"])
            o = summarize_times(TIMING["oracle_calls"])
            row = {
                "n_orgs": n_orgs, "disclosure": level,
                "z3_count": z["count"], "z3_mean_ms": z["mean_ms"],
                "z3_median_ms": z["median_ms"], "z3_p95_ms": z["p95_ms"], "z3_max_ms": z["max_ms"],
                "projection_count": p["count"], "projection_mean_ms": p["mean_ms"],
                "projection_median_ms": p["median_ms"], "projection_p95_ms": p["p95_ms"], "projection_max_ms": p["max_ms"],
                "oracle_count": o["count"], "oracle_mean_ms": o["mean_ms"],
                "oracle_median_ms": o["median_ms"], "oracle_p95_ms": o["p95_ms"], "oracle_max_ms": o["max_ms"],
            }
            rows.append(row)
            print(f"n={n_orgs:2d} disclosure={level:6s} | Z3 median={z['median_ms']:.4f} ms p95={z['p95_ms']:.4f} ms max={z['max_ms']:.4f} ms | projection median={p['median_ms']:.4f} ms p95={p['p95_ms']:.4f} ms | oracle median={o['median_ms']:.4f} ms p95={o['p95_ms']:.4f} ms")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print("wrote", csv_path)
    return rows


def exp_false_negative_analysis(seeds, levels=DISCLOSURE_LEVELS, csv_path="results/scenario2_false_negatives.csv"):
    """
    RQ4: report TP/FP/FN/TN and the FN rate per disclosure level, with
    examples naming the witnessing constraint.
    """
    print("\n=== RQ4: false-negative analysis ===")
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    rows = []
    for level in levels:
        tp = fp = fn = tn = 0
        examples = []
        for seed in seeds:
            orgs, resources = organization_generator(4, 6, 6, "Medium", seed)
            goals = active_goals(orgs, "normal")
            for r, gs in by_resource(goals, resources).items():
                # Only interaction points count: a resource used by fewer than
                # two goals cannot host a cross-organizational conflict, and
                # counting it as a TN inflates the negative class. This mirrors
                # the filter applied in score_snapshot and visibility_demo.
                if len(gs) < 2:
                    continue
                truth = detect_oracle(gs)
                pred = detect_projection(gs, level)
                if pred and truth: tp += 1
                elif pred and not truth: fp += 1
                elif not pred and truth:
                    fn += 1
                    if len(examples) < 5:
                        examples.append((seed, r, len(gs), explain(gs)))
                else: tn += 1
        fn_rate = fn / (fn + tp) if (fn + tp) else 0.0
        rows.append({"level": level, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "fn_rate": fn_rate})
        print(f"disclosure={level:6s} TP={tp:5d} FP={fp:5d} FN={fn:5d} TN={tn:5d} | FN rate={fn_rate:.4f}")
        for seed, r, ng, reason in examples:
            print(f"  FN example seed={seed} resource={r} goals={ng}: {reason}")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print("wrote", csv_path)
    return rows


# =====================
#  Plots (one per RQ)
# =====================

def plot_scarcity_f1(summary, path):
    """
    RQ2: F1 of each condition vs scarcity.
    """
    sc = [r["scarcity"] for r in summary]
    plt.figure(figsize=(6, 4))
    plt.plot(sc, [r["surface"]["f1"]    for r in summary], "o-",  label="surface-only")
    plt.plot(sc, [r["projection"]["f1"] for r in summary], "s-",  label="projection-augmented")
    plt.plot(sc, [r["oracle"]["f1"]     for r in summary], "d--", label="oracle (upper bound)")
    plt.xlabel("resource scarcity (demand / capacity)")
    plt.ylabel("F1")
    plt.ylim(-0.05, 1.05)
    plt.title("RQ2: detection quality vs scarcity")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path); plt.close(); print("wrote", path)


def plot_scarcity_tpr_fpr(summary, path):
    """
    RQ2: TPR and FPR -- where surface-only really fails.
    """
    sc = [r["scarcity"] for r in summary]
    plt.figure(figsize=(6, 4))
    plt.plot(sc, [r["surface"]["tpr"]    for r in summary], "o-",  label="surface TPR")
    plt.plot(sc, [r["surface"]["fpr"]    for r in summary], "o--", label="surface FPR")
    plt.plot(sc, [r["projection"]["tpr"] for r in summary], "s-",  label="projection TPR")
    plt.plot(sc, [r["projection"]["fpr"] for r in summary], "s--", label="projection FPR")
    plt.xlabel("resource scarcity (demand / capacity)")
    plt.ylabel("rate")
    plt.ylim(-0.05, 1.05)
    plt.title("RQ2: recall (TPR) vs false-positive rate")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path); plt.close(); print("wrote", path)


def plot_scale(summary, path):
    """
    RQ3: F1 vs number of organizations.
    """
    ns = [r["n"] for r in summary]
    plt.figure(figsize=(6, 4))
    plt.plot(ns, [r["surface"]["f1"]    for r in summary], "o-", label="surface-only")
    plt.plot(ns, [r["projection"]["f1"] for r in summary], "s-", label="projection-augmented")
    plt.xlabel("number of organisations n")
    plt.ylabel("F1")
    plt.ylim(-0.05, 1.05)
    plt.title("RQ3: scaling the federation")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path); plt.close(); print("wrote", path)



def plot_disclosure(summary, path):
    """
    RQ4: privacy/coordination trade-off.
    """
    levels = [r["level"] for r in summary]
    x = range(len(levels))
    plt.figure(figsize=(6, 4))
    plt.plot(x, [r["tpr"] for r in summary], "o-", label="TPR (recall)")
    plt.plot(x, [r["fpr"] for r in summary], "s--", label="FPR")
    plt.plot(x, [r["f1"]  for r in summary], "^-", label="F1")
    plt.xticks(list(x), levels)
    plt.xlabel("disclosure level"); plt.ylabel("rate")
    plt.ylim(-0.05, 1.05)
    plt.title("RQ4: privacy / coordination trade-off")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path); plt.close(); print("wrote", path)


def plot_disclosure_bars(summary, path):
    """
    RQ4: privacy/coordination trade-off, as a grouped bar plot.
    For each disclosure level we show three bars: TPR, FPR, F1.
    """
    levels = [r["level"] for r in summary]
    metrics = [("tpr", "TPR (recall)", "#1f77b4"),
               ("fpr", "FPR", "#d62728"),
               ("f1", "F1", "#2ca02c")]
    x = range(len(levels))
    width = 0.26

    plt.figure(figsize=(6, 4))
    for i, (key, label, color) in enumerate(metrics):
        offsets = [xi + (i - 1) * width for xi in x]
        vals = [r[key] for r in summary]
        bars = plt.bar(offsets, vals, width=width, label=label, color=color)
        # annotate each bar with its value
        for off, v in zip(offsets, vals):
            plt.text(off, v + 0.02, f"{v:.2f}", ha="center", va="bottom",
                     fontsize=8)

    plt.xticks(list(x), levels)
    plt.xlabel("disclosure level");
    plt.ylabel("rate")
    plt.ylim(0, 1.12)
    plt.title("RQ4: privacy / coordination trade-off")
    plt.legend(loc="upper left", framealpha=0.9)
    plt.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(path);
    plt.close();
    print("wrote", path)


# =======================================================
#  Two demos that print conflicts as human-readable text
# =======================================================

def live_orgs(orgs, phase):
    """
    This function filters each organization’s goals to only those active in the given operational phase ("normal" or "emergency").
    Preparing the list of organizations for conflict detection in a simulation that alternates between normal and emergency modes.
    The filtered goals are then passed to all_interactions and score_snapshot to evaluate detection performance under different phases.

    :param orgs: A list of organization dictionaries.
    :param phase: String, either "normal" or "emergency".
    """
    # A new list of organization dictionaries with the same structure as the input,
    # but each organization’s "goals" list is replaced with the filtered list of active goals.
    return [dict(name=o["name"],
                 goals=[g for g in o["goals"]
                        if g["phase"] == "normal" or phase == "emergency"])
            for o in orgs]


def simulation_demo(orgs, resources, capacity=2.0, disclosure="coarse",
                    horizon=15, emergency_window=(7, 14)):
    """
    This function implements a SimPy discrete‑event simulation that evaluates conflict detection across a
    federation of organizations as the system transitions from normal --> emergency --> normal operation.

    SimPy demo. Drives the federation through normal --> emergency --> normal.

    At every tick and for every shared resource, run BOTH detectors:
      - OPERATIONAL (surface) : total demand > capacity (cheap, observable,
                                 no private requirements needed)
      - SEMANTIC (SAT)        : requirements jointly UNSATISFIABLE under the
                                 shared physics (ground truth, via z3)

    Each resource is then labeled with its confusion-matrix cell:
       TP --> both detectors fire
       FP --> surface fires but goals are achievable under degraded throughput
              ("the decision is based only on resource demand and declared
              labels, but at the goal level both goals are achievable")
       FN --> surface silent but a real semantic conflict is happening
              ("from the surface, everything looks green, but at the goal
              level there is a semantic conflict") -- a LATENT conflict
       TN --> not printed (uninteresting)

    :param orgs: A list of organization dictionaries (each with "name" and "goals")
    :param resources: A list of resource names (scope for interactions).
    :param capacity: Uniform resource capacity (default 2.0).
    :param disclosure: String, either "coarse" or "emergency".
    :param horizon: Float value representing the horizon of each organization.
    :param emergency_window: Float value representing the window of emergency detection.
    """
    env = simpy.Environment() # Create SimPy environment.
    e_lo, e_hi = emergency_window

    def tick(env):
        while True:
            t = env.now
            phase = "emergency" if e_lo <= t < e_hi else "normal"
            tag = "EMERGENCY" if phase == "emergency" else "normal   "

            # Interactions on currently-active goals, then group per resource.
            live = live_orgs(orgs, phase)
            inter = all_interactions(live, resources)
            groups = goals_on_resource(inter)

            interesting = False
            for r in sorted(groups):
                gs = groups[r]
                if len(gs) < 2:
                    continue
                op  = detect_surface(gs, capacity) # Operational verdict.
                sem = detect_oracle(gs) # Semantic verdict.
                lab = label_cell(op, sem)
                if lab == "TN":
                    continue # nothing to say
                interesting = True
                who   = ", ".join(f"{g['org']}.{g['name']}" for g in gs)
                total = sum(g["demand"] for g in gs)
                print(f"t={t:2d} [{tag}] resource '{r}'  [{lab}]  ({who})")
                # operational explanation - Operational explanation: total demand vs capacity and verdict (OVER or ok).
                op_word = "OVER" if op else "ok  "
                print(f"             operational : demand={total:.2f}  vs capacity={capacity:.2f}  -> {op_word}")
                # semantic explanation - if conflict, call explain(gs, capacity); otherwise state satisfiable.
                if sem:
                    print(f"             semantic    : {explain(gs, capacity=capacity)}")
                else:
                    print(f"             semantic    : requirements ARE satisfiable (no semantic conflict)")
                print(f"             note        : {LABEL_NOTES[lab]}")
            if not interesting:
                print(f"t={t:2d} [{tag}]  no conflicts on either view")

            yield env.timeout(1)
            if env.now >= horizon:
                return

    env.process(tick(env)) # Run the simulation.
    env.run()


def visibility_demo(orgs, resources, capacity=2.0, phase="emergency"):
    """
    The function generates a static snapshot of how the confusion label for each resource changes
    across the three disclosure levels ("full", "coarse", "none").
    It is a deterministic demonstration (no random seeds, no time steps) intended to illustrate the privacy/coordination
    trade‑off at a single moment in the federation’s operation.

    Compact recap of the three disclosure passes on one moment of one
    federation. For each resource we report the confusion-cell label
    (TP / FP / FN / TN) under each of full / coarse / none.

    Reading along a row shows how the label SHIFTS as disclosure decreases.
    This mirrors the summary table of the smart-port walk-through.

    :param orgs: A list of organization dictionaries (each with "name" and "goals").
    :param resources: A list of resource names to consider (scope).
    :param capacity: Uniform resource capacity (default 2.0). Used by the surface detector.
    :param phase: Operational phase, either "normal" or "emergency" (default "emergency"). Determines which goals are active.
    """
    print(f"\n--- summary: per-resource verdict vs the fixed oracle ground truth ---")
    print(f"(surface = disclosure-independent; projection shown per level, phase={phase})\n")

    live = live_orgs(orgs, phase) # Compute active goals for each organization.
    inter = all_interactions(live, resources) # Find all cross‑organization interactions.
    groups = goals_on_resource(inter) # Group goals by resource (each resource maps to a list of unique goals).

    # GROUND TRUTH is the ORACLE (SAT on the FULL goals), which does NOT depend
    # on disclosure. We score TWO predictors against it:
    #   surface : demand > capacity (disclosure-independent),
    #   projection : SAT on goals projected at each level (disclosure-dependent).
    surface = {}
    proj = {}
    for r, gs in groups.items():
        if len(gs) < 2:
            continue # Not an interaction point.
        truth = detect_oracle(gs)                       # fixed ground truth
        surface[r] = label_cell(detect_surface(gs, capacity), truth)
        for lv in ("full", "coarse", "none"):
            pred = detect_projection(gs, lv)            # projection at this level
            proj.setdefault(r, {})[lv] = label_cell(pred, truth)

    if not proj:
        print("  (no interaction points)")
        return

    # Print the table: surface (fixed) + projection at each level.
    print(f"{'resource':10s} | {'surface':>7s} | {'full':>6s} | {'coarse':>6s} | "
          f"{'none':>6s} | projection shift")
    print(f"{'-'*10:10s}-+-{'-'*7:7s}-+-{'-'*6:6s}-+-{'-'*6:6s}-+-{'-'*6:6s}"
          f"-+------------------")
    for r in sorted(proj):
        row = proj[r]
        seq = f"{row['full']} -> {row['coarse']} -> {row['none']}"
        print(f"{r:10s} | {surface[r]:>7s} | {row['full']:>6s} | {row['coarse']:>6s} | "
              f"{row['none']:>6s} | {seq}")

    # Dynamic read-out: derive the diagnosis per resource from its row shape.
    print("\nRead-out:")
    for r in sorted(proj):
        row = proj[r]
        diagnosis = diagnose_row(row["full"], row["coarse"], row["none"], surface[r])
        print(f"  - '{r}': surface={surface[r]}, projection {row['full']} -> "
              f"{row['coarse']} -> {row['none']}.  {diagnosis}")


def diagnose_row(full, coarse, none, surface=None):
    """
    Return a plain-language interpretation of one resource's row, scored
    against the FIXED oracle ground truth. The projection labels full/coarse/
    none describe how detection degrades as disclosure drops, while the truth
    never changes; the surface label (optional) may differ.

    :param full: projection label under full disclosure.
    :param coarse: projection label under coarse disclosure.
    :param none: projection label under none disclosure.
    :param surface: surface predictor's label vs the oracle (optional).
    """
    parts = []

    # Headline: the projection's behavior against the fixed truth.
    if full == coarse == none:
        if full == "TP":
            parts.append("a genuine conflict the projection detects at every "
                         "disclosure level (resilient detection).")
        elif full == "FN":
            parts.append("a real conflict the projection never sees at any "
                         "level --> not even full disclosure exposes it.")
        elif full == "TN":
            parts.append("no semantic conflict; the projection correctly "
                         "abstains at every level.")
        elif full == "FP":
            parts.append("the projection raises a conflict the oracle denies "
                         "--> a spurious projection alarm.")
    else:
        if full == "TP" and coarse == "FN":
            parts.append("the DANGEROUS regression: detected under full, but "
                         "coarsening hides the constraint that creates the "
                         "conflict, so the projection silently misses it (FN) "
                         "while the violation persists.")
        elif full == "TP" and none == "FN":
            parts.append("detected under full/coarse, but lost under none "
                         "(no fragment published, so the conflict becomes "
                         "invisible).")
        if not parts:
            parts.append(f"projection shifts {full} -> {coarse} -> {none}.")

    # Surface/projection disagreement (the spurious- and latent-conflict cases).
    if surface == "FP" and full == "TN":
        parts.append("The surface raises a false alarm (FP) here that the "
                     "projection correctly resolves to TN.")
    if surface == "FN" and full == "TP":
        parts.append("The surface misses this latent conflict (FN) that the "
                     "projection catches under sufficient disclosure.")

    return "  ".join(parts)


if __name__ == "__main__":
    seeds_main = range(40)

    # ----> RQ2-RQ4 (RQ1 is scenario_1's smart-port walk-through)
    # RQ2: detection quality across conditions, vs scarcity
    s1 = exp_scarcity_sweep(seeds_main, [0.3, 0.6, 0.9, 1.2, 1.5])
    # RQ3: robustness as the federation scales
    s2 = exp_scale_sweep(seeds_main, [3, 6, 10, 15, 20])
    # RQ4: privacy / coordination trade-off across the disclosure ladder
    s3 = exp_disclosure(seeds_main)

    plot_scarcity_f1(s1, "plots/plot_rq2_f1.png")
    plot_scarcity_tpr_fpr(s1, "plots/plot_rq2_tpr_fpr.png")
    plot_scale(s2, "plots/plot_rq3_scale.png")
    plot_disclosure_bars(s3, "plots/plot_rq4_disclosure_bars.png")

    # ---- printable demos on one example federation ------------------
    print("\n=========================================================")
    print(" SimPy simulation demo (one federation, phase changes)")
    print("===========================================================")
    orgs, resources = organization_generator(n_orgs=4, goals_per_org=6,
                                             n_resources=6, overlap="High",
                                             seed=20) # seed shows all 4 cells (TP/FP/FN/TN)
    simulation_demo(orgs, resources, capacity=2.0, disclosure="coarse")

    print("\n===========================================================")
    print(" Visibility demo: per-resource label across disclosure levels")
    print("=============================================================")
    visibility_demo(orgs, resources, capacity=2.0, phase="emergency")

    # ---- additional measurements ---------------------
    exp_timing(
        seeds=range(40),
        n_orgs_list=[3, 6, 10, 15, 20],
        disclosure_levels=("full", "coarse", "none"),
        csv_path="results/scenario2_timing.csv",
    )
    exp_false_negative_analysis(
        range(40),
        csv_path="results/scenario2_false_negatives.csv",
    )