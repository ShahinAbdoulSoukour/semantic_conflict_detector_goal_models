"""
Federated smart-port scenario.
SimPy drives the clock; z3 does conflict detection by SAT.

Goal model
----------
Each organization's goal model is a refinement tree:
nodes  = goals
edges  = refinement (an abstract goal is decomposed into subgoals); this is the partial order
leaves = the operational goals; only the LEAVES depend on resources and
         carry requirements. Conflict detection acts on the leaves.

Three organizations share port resources:
VTS = Vessel Traffic Service, CL = Cargo Logistics, and EM = Environmental Monitoring
VTS: safe navigation, berth scheduling, emergency response (approach channel)
CL: container handling, crane allocation, supply-chain coordination
EM: air-quality sensing, noise regulation, compliance reporting

Two notions of conflict, both detected per resource
---------------------------------------------------
RESOURCE conflict (operational, "surface-only")
Demand on the resource exceeds its capacity. This is what a surface
monitor sees --> declared QoS, load, no private requirements.
Computed by `resource_conflict()`.

SEMANTIC conflict (assumption-level, ground truth)
The goals' REQUIREMENTS on the resource (exclusivity / max latency /
max staleness) are jointly UNSATISFIABLE under the shared physics.
Computed by `is_conflict()` via z3 SAT.
"""

import random
import simpy
from z3 import Solver, Int, Real, sat


# ---------------------------------------------------------------------------
# Shared "physics": rules every organisation agrees on. They connect how many
# goals share a resource to the latency and data-freshness everyone observes.
# ---------------------------------------------------------------------------
BASE_LATENCY = 1.0
LATENCY_PER_USER = 1.0
BASE_STALENESS = 5.0
STALENESS_REALLOC = 6.0

# Capacities of the shared resources (units of "demand").
# Used by the SURFACE / operational detector: resource_conflict().
CAPACITY = {
    "comms":    1.5,
    "berth":    1.5,
    "tug":      1.0,
    "ais_feed": 2.0,
}


# ---- ORGANIZATION GENERATOR ----
# Each goal carries a `demand` (used by the surface detector) plus its
# requirements (used by the semantic detector). Together they let the same
# scenario exhibit all four cells TP / FP / FN / TN.
MENU = {
    # VTS: safe navigation, berth scheduling, emergency response.
    "VTS": {
        "root": "manage_approach_channel",
        "edges": {
            "manage_approach_channel": ["safe_navigation", "berth_scheduling",
                                        "emergency_response"],
            "safe_navigation": ["safe_transit"],
            "berth_scheduling": ["berth_schedule"],
            "emergency_response": ["clear_channel", "priority_comms"],
        },
        "leaves": {
            # comms TP : both demand (overloaded) AND latency (semantic) clash
            "safe_transit":  dict(resource="comms", demand=1.0, max_latency=2.0),
            # berth FP : heavy demand but no requirement to violate -> harmless contention
            "berth_schedule": dict(resource="berth", demand=1.0),
            # tug TP : exclusivity (semantic) + heavy demand
            "clear_channel": dict(resource="tug", demand=0.8, exclusive=True,
                                  phase="emergency"),
            # ais_feed FN : low demand (surface sees nothing) but degrades freshness
            "priority_comms": dict(resource="ais_feed", demand=0.3,
                                   degrades_freshness=True, phase="emergency"),
        },
    },
    # CL: container handling, crane allocation, supply-chain coordination.
    "CL": {
        "root": "run_terminal",
        "edges": {
            "run_terminal": ["container_handling", "supply_chain"],
            "container_handling": ["crane_ops", "unload_ship"],
            "supply_chain": [],
        },
        "leaves": {
            "crane_ops":   dict(resource="comms", demand=1.0),
            "unload_ship": dict(resource="tug",   demand=0.8),
        },
    },
    # EM: air-quality sensing, noise regulation, compliance reporting.
    "EM": {
        "root": "environmental_compliance",
        "edges": {
            "environmental_compliance": ["air_quality", "noise_regulation"],
            "air_quality": ["air_quality_watch"],
            "noise_regulation": ["noise_report"],
        },
        "leaves": {
            # ais_feed FN side: low demand, but staleness bound is what gets violated
            "air_quality_watch": dict(resource="ais_feed", demand=0.3,
                                      max_staleness=10.0),
            # berth FP side: heavy demand, no QoS bound
            "noise_report": dict(resource="berth", demand=1.0),
        },
    },
}


def goal_generator(org, name, leaf_spec):
    """
    This Python function creates a dictionary representing a leaf goal.
    Build ONE leaf goal, filling in the defaults.

    :param org: The organization or system this goal belongs to.
    :param name: A unique identifier for this goal.
    :param leaf_spec: A dictionary containing custom overrides for the default goal properties.
    """
    g = dict(org=org, name=name, kind="leaf", children=[],
             resource=None, demand=0.5,
             exclusive=False, max_latency=None,
             max_staleness=None, degrades_freshness=False, phase="always")
    g.update(leaf_spec)
    return g


def goal_model_generator(org):
    """
    This function builds a goal model graph for a given organization (org) using a global MENU specification.
    It returns a dictionary containing the root goal and a mapping of all goal nodes (both abstract and leaf).

    :param org: The organization.
    """
    spec = MENU[org] # Retrieve the organization's specification
    nodes = {}
    # Create abstract (non‑leaf) goals
    # Each abstract goal has a kind of "abstract" and a list of child names.
    # No resource, demand, or other leaf‑specific fields are set.
    for parent, children in spec["edges"].items():
        nodes[parent] = dict(org=org, name=parent, kind="abstract",
                             children=list(children))
    # Create leaf goals
    # Calls the previously defined goal_generator to build a full leaf goal dictionary.
    for leaf_name, leaf_spec in spec["leaves"].items():
        nodes[leaf_name] = goal_generator(org, leaf_name, leaf_spec)
    # Return the complete goal model
    return dict(root=spec["root"], nodes=nodes)


def leaves(model):
    """
    This function extracts all leaf goals from a goal model dictionary.

    :param model: A dictionary with a key "nodes" that maps goal names to goal dictionaries (the output format from goal_model_generator)
    """
    # It iterates over model["nodes"].values() and keeps only those nodes where n["kind"] == "leaf".
    # It returns a list of leaf goal dictionaries.
    return [n for n in model["nodes"].values() if n["kind"] == "leaf"]


def organization_generator():
    """
    This function generates data for multiple organizations and a global resource pool.
    """
    orgs = []
    # Iterate over a fixed set of organization names
    for name in ("VTS", "CL", "EM"):
        model = goal_model_generator(name) # Generate a goal model for that organization
        # Append an organization dictionary
        orgs.append(dict(
            name=name,
            model=model,
            resources=sorted({g["resource"] for g in leaves(model)}), # Collect all resources used by leaf goals
        ))
    # Build a global resource pool across all organizations
    # Loop over each organization o in orgs, then over each leaf goal g in that organization’s model, and collect g["resource"].
    resource_pool = sorted({g["resource"] for o in orgs for g in leaves(o["model"])})

    return orgs, resource_pool


def interactions(org, other_org, resources):
    """
    This function identifies interactions between two organizations based on shared resource usage.

    :param org: dictionary representing an organization.
    :param other_org: dictionary representing an organization.
    :param resources: a list or set of resource names to consider (e.g., the global resource pool from organization_generator)
    """
    out = []
    # Double loop over all goals of org and all goals of other_org.
    # For each pair (g, h), check if they use the same resource, and that resource is in the provided resources list.
    # If both conditions hold, append a tuple (resource, goal_g, goal_h) to the output list.
    for g in org["goals"]:
        for h in other_org["goals"]:
            if g["resource"] == h["resource"] and g["resource"] in resources:
                out.append((g["resource"], g, h))

    # A list of tuples, each representing a shared resource interaction between a goal of org and a goal of other_org.
    return out


def all_interactions(orgs, resources):
    """
    This function computes all pairwise interactions across a list of organizations.

    :param orgs: A list of organization dictionaries.
    :param resources: A list/set of resource names to filter on (passed directly to interactions).
    """
    out = []
    # Loop over all unordered pairs (i, j) where i < j (so each pair is considered only once, no self‑pairing).
    # For each pair, call interactions(orgs[i], orgs[j], resources) to get all shared‑resource interactions between those two organizations.
    # Concatenate the resulting list to the out list.
    for i in range(len(orgs)):
        for j in range(i + 1, len(orgs)):
            out += interactions(orgs[i], orgs[j], resources)

    # A single list containing all interaction tuples (resource, goal_from_org_i, goal_from_org_j) for every unique pair of organizations in orgs.
    return out


# ===========================================================================
#  CONFLICT DETECTION  -- two detectors, side by side
# ===========================================================================

def goal_projection(goal, visible):
    """
    This function implements a privacy projection for leaf goals, controlling how much detail about a goal is revealed to other parties (e.g., other organizations or agents).

    :param goal: A leaf goal dictionary.
    :param visible: A string indicating the desired privacy level ("full", "coarse", and "none").
                    "full" – returns the unmodified goal dictionary. All fields are visible.
                    "coarse" – returns a copy of the goal dictionary, but with max_staleness explicitly set to None.
                    "none" - the goal is completely hidden.
    """
    if visible == "full":
        return goal
    if visible == "coarse":
        return dict(goal, max_staleness=None)
    return None


# --- (1) OPERATIONAL / SURFACE detector ------------------------------------
def resource_conflict(goals_on_r, capacity):
    """
    This function detects resource conflicts by comparing the total demand of a set of goals against the available capacity of a resource.

    :param goals_on_r: A list of leaf goals that are all assigned to the same resource (each goal is a dictionary with a "demand" key, typically a float or int representing resource usage).
    :param capacity: The maximum total demand that the resource can handle.
    """
    if len(goals_on_r) < 2:
        return False
    return sum(g["demand"] for g in goals_on_r) > capacity


# --- (2) SEMANTIC / SAT detector -------------------------------------------
def is_conflict(goals_on_resource):
    """
    This function detects semantic conflicts among goals competing for the same resource by using a SAT/SMT solver (Z3).
    Unlike the simple demand‑capacity check in resource_conflict, this considers richer constraints like exclusivity,
    maximum latency, and maximum staleness.
    SEMANTIC conflict by SAT: are the goals' REQUIREMENTS jointly satisfiable on this resource?
    Unsatisfiable (unsat) => CONFLICT.

    :param goals_on_resource: A list of leaf goal dictionaries, all contending for the same resource.
    """
    # Check for freshness degradation
    realloc = any(g["degrades_freshness"] for g in goals_on_resource)
    s = Solver()
    # Initialize Z3 solver and variables.
    nshare = Int("nshare") # Number of goals sharing the resource (equal to the number of goals in the list).
    latency = Real("latency") # Expected response latency of the resource, derived from a base latency plus a per‑user overhead.
    staleness = Real("staleness") # Maximum age of data provided by the resource, possibly increased if reallocation is allowed.

    # Add global performance equations.
    s.add(nshare == len(goals_on_resource))
    s.add(latency == BASE_LATENCY + LATENCY_PER_USER * nshare)
    s.add(staleness == BASE_STALENESS * (STALENESS_REALLOC if realloc else 1.0))
    # These model resource performance as a function of how many goals are sharing it.

    # Add per‑goal constraints
    for g in goals_on_resource:
        if g["exclusive"]:
            s.add(nshare == 1)
        if g["max_latency"] is not None:
            s.add(latency <= g["max_latency"])
        if g["max_staleness"] is not None:
            s.add(staleness <= g["max_staleness"])

    # Check satisfiability.
    # If the solver finds a model (sat), all goals’ requirements can be met simultaneously --> no conflict --> return False.
    # If unsatisfiable (unsat or unknown) --> conflict exists --> return True.
    return s.check() != sat


def both_views(inter, capacity, resources, visible):
    """
    This function evaluates two conflict detection methods (operational/resource vs. semantic/SAT) on the interactions
    between organizations, under a specified privacy projection level.

    :param inter: Output from all_interactions for each pair of organizations sharing a resource.
    :param capacity: Maps each resource name --> its total capacity (a number). Used by the surface detector.
    :param resources: A list of leaf goal dictionaries, all contending for the same resource.
    :param visible: Privacy level passed to goal_projection: "full", "coarse", or any other (which hides the goal).

    For every resource in scope, run BOTH detectors and return:
        per_resource[r] = dict(
            goals      : the goals sharing r (the FULL goals, for printing),
            resource   : True/False  (operational, by demand vs capacity),
            semantic   : True/False  (SAT on the DISCLOSED fragments),
            label      : "TP" | "FP" | "FN" | "TN"
        )

    Convention: SEMANTIC conflict is the ground truth; the SURFACE/RESOURCE
    detector is the predictor.
    So FP = surface alarms but goals fine; FN = surface silent but a real semantic conflict (a LATENT conflict).

    The surface detector reads `demand` and `capacity`, which are OBSERVABLE infrastructure facts -- the privacy projection doesn't hide them.
    So the surface verdict is reported for every resource regardless of `visible`.
    The semantic verdict, however, only sees the disclosed fragments: under visible="none" all fragments are missing, so it falls back to False.
    """

    scope = set(resources) # Only resources present in resources are processed.

    # Group full goals by resource (surface detector sees these as-is).
    full_seen = {}
    for r, g_a, g_b in inter:
        if r not in scope:
            continue
        for g in (g_a, g_b):
            full_seen.setdefault(r, {})[(g["org"], g["name"])] = g

    # Group projected fragments by resource (semantic detector sees these).
    proj_seen = {}
    for r, g_a, g_b in inter:
        if r not in scope:
            continue
        for g in (g_a, g_b):
            view = goal_projection(g, visible)
            if view is None:
                continue
            proj_seen.setdefault(r, {})[(g["org"], g["name"])] = view

    per_resource = {}
    # For each resource that has at least one full goal
    for r, full_map in full_seen.items():
        gs_full = list(full_map.values()) # List of full goals on this resource.
        gs_proj = list(proj_seen.get(r, {}).values()) # List of projected goals (could be empty if all goals were hidden).
        op  = resource_conflict(gs_full, capacity[r]) # Demand is observable
        sem = is_conflict(gs_proj) if gs_proj else False # SAT on fragments only
        if   op and sem:        label = "TP" # Surface says conflict (True) and semantic says conflict (True).
        elif op and not sem:    label = "FP" # Surface says conflict, but semantic says no conflict --> surface alarm is false.
        elif not op and sem:    label = "FN" # Surface says no conflict, but semantic says conflict --> latent conflict missed.
        else:                   label = "TN" # Both agree no conflict.
        # Build result dictionary
        per_resource[r] = dict(goals=gs_full, resource=op, semantic=sem, label=label)
    return per_resource


# ===========================================================================
#  Explanations  (one per detector + a label-specific note)
# ===========================================================================

def explain_resource(goals_on_r, capacity_r):
    """
    Plain-language reason for an OPERATIONAL (surface) conflict.
    :param goals_on_r: A list of leaf goal dictionaries that are all assigned to the same resource. Each goal is expected to have at least the keys "org", "name", and "demand".
    :param capacity_r: The total capacity of the resource (a number, usually float or int).
    """
    total = sum(g["demand"] for g in goals_on_r) # Computes total demand.
    who = ", ".join(f"{g['org']}.{g['name']}(d={g['demand']})" for g in goals_on_r)
    # Returns a human‑readable string.
    return (f"combined demand {total:.2f} exceeds capacity {capacity_r:.2f} "
            f"-- contenders: {who}")


def explain_semantic(goals_on_r):
    """
    Plain-language reason for a SEMANTIC (SAT) conflict.

    :param goals_on_r: A list of leaf goal dictionaries (the same list that would be passed to is_conflict).
    """
    # Calculate shared resource performance.
    n = len(goals_on_r)
    realloc = any(g["degrades_freshness"] for g in goals_on_r)
    latency = BASE_LATENCY + LATENCY_PER_USER * n
    staleness = BASE_STALENESS * (STALENESS_REALLOC if realloc else 1.0)

    why = []
    # Check each goal’s requirements.
    # For every goal g, it evaluates possible violations
    for g in goals_on_r:
        if g["exclusive"] and n > 1:
            why.append(f"{g['org']}.{g['name']} needs exclusive access "
                       f"but {n} goals share it")
        if g["max_latency"] is not None and latency > g["max_latency"]:
            why.append(f"{g['org']}.{g['name']} needs latency<={g['max_latency']} "
                       f"but {n} users make it {latency:.0f}")
        if g["max_staleness"] is not None and staleness > g["max_staleness"]:
            why.append(f"{g['org']}.{g['name']} needs data<={g['max_staleness']}min "
                       f"but reallocation made it {staleness:.0f}min old")
    return "; ".join(why)


LABEL_NOTES = {
    "TP": "Both detectors agree: resource overloaded AND goals' "
          "requirements are unsatisfiable. A genuine conflict.",
    "FP": "Surface FALSE ALARM: demand exceeds capacity, but the goals' "
          "requirements ARE jointly satisfiable -- both goals are still "
          "achievable under degraded throughput. No semantic conflict.",
    "FN": "Surface MISS (LATENT conflict): from load alone everything "
          "looks green, but the goals' assumptions are jointly "
          "unsatisfiable. Only the semantic/SAT view catches it.",
    "TN": "All clear on both views.",
}


# ===========================================================================
#  Putting it together with SimPy
# ===========================================================================

def is_active(goal, emergency):
    """
    This function determines whether a goal is active given the current operational mode (normal vs. emergency).

    :param goal: A goal dictionary that contains a "phase" key (string).
    :param emergency: A boolean flag indicating whether the system is in emergency mode.
    """
    return goal["phase"] == "always" or (goal["phase"] == "emergency" and emergency)


def live_orgs(orgs, emergency):
    """
    This function filters each organization’s goals to only those that are active under the current emergency status,
    returning a simplified representation.

    :param orgs: A list of organization dictionaries (as produced by organization_generator), each containing "name" and "model" keys.
    :param emergency: A boolean flag passed to is_active (indicates whether the system is in emergency mode).
    """
    return [dict(name=o["name"],
                 goals=[g for g in leaves(o["model"]) if is_active(g, emergency)])
            for o in orgs]


def print_goal_model(org):
    """
    This function prints a visual tree representation of an organization’s goal hierarchy.

    :param org: An organization dictionary (as from organization_generator)
    """
    model = org["model"]
    print(f"{org['name']} goal model (graph):")
    # Define recursive walker
    def walk(name, depth):
        node = model["nodes"][name]
        if node["kind"] == "leaf":
            tag = f"  [resource: {node['resource']}, demand={node['demand']}]"
        else:
            tag = ""
        print("    " + "  " * depth + "- " + name + tag)
        for child in node.get("children", []):
            walk(child, depth + 1)
    walk(model["root"], 0)



def port(env, orgs, pool, visible="full"):
    """
    SimPy process: at each tick, run BOTH detectors on every resource and print a per-resource confusion-cell label (TP / FP / FN / TN).
    The surface detector's predictions are compared against the semantic ground truth seen UNDER `visible` disclosure -- so the same scenario
    yields different per-resource labels at different disclosure levels.

    :param env: SimPy environment (manages simulation time).
    :param orgs: List of organization dictionaries (from organization_generator).
    :param pool: Global resource pool (list of resource names, from organization_generator).
    :param visible: Privacy level ("full", "coarse", or other) passed to both_views. Default "full".
    """
    while True:
        t = env.now # Get current simulation time.
        emergency = t >= 5 # Determine emergency mode (emergency is active from time 5 onward).
        tag = "EMERGENCY" if emergency else "Normal   "

        # Compute all interactions.
        inter = all_interactions(live_orgs(orgs, emergency), pool)
        # Run both detectors.
        view = both_views(inter, CAPACITY, pool, visible=visible)

        # Print a timestamped header.
        print(f"\nt={t} [{tag}]")
        if not view:
            print("  (no interaction points)")
        for r in sorted(view):
            v = view[r]
            who = ", ".join(f"{g['org']}.{g['name']}" for g in v["goals"])
            print(f"  resource '{r}': RESOURCE={v['resource']}  SEMANTIC={v['semantic']}"
                  f"  -> {v['label']}  ({who})")
            if v["label"] == "TP":
                print(f"      surface says:  {explain_resource(v['goals'], CAPACITY[r])}")
                print(f"      semantic says: {explain_semantic(v['goals'])}")
                print(f"      note: {LABEL_NOTES['TP']}")
            elif v["label"] == "FP":
                # Surface false alarm: only the operational reason exists
                print(f"      surface says:  {explain_resource(v['goals'], CAPACITY[r])}")
                print(f"      semantic says: requirements ARE satisfiable (no semantic conflict)")
                print(f"      note: {LABEL_NOTES['FP']}")
            elif v["label"] == "FN":
                # Latent conflict: only the semantic reason exists
                total = sum(g['demand'] for g in v['goals'])
                print(f"      surface says:  demand {total:.2f} <= capacity {CAPACITY[r]:.2f} (no alarm)")
                print(f"      semantic says: {explain_semantic(v['goals'])}")
                print(f"      note: {LABEL_NOTES['FN']}")

        yield env.timeout(1) # Wait 1 second.
        # Stop simulation when env.now > 6 (i.e., after processing t=6). The simulation runs at t=0,1,2,3,4,5,6.
        if env.now > 6:
            return


def summary_table(orgs, pool):
    """
    Compact recap of the three disclosure passes.
    For each resource we show the confusion-cell label (TP / FP / FN / TN) under each of full / coarse / none.
    Reading along a row shows how the label SHIFTS as disclosure decreases -- which is the privacy/coordination trade-off.

    :param orgs: List of organization dictionaries (from organization_generator).
    :param pool: Global resource pool (list of resource names).
    """
    print("\n--- summary: per-resource label across the three disclosure levels ---")
    print("(rows = resources, columns = visible=full / coarse / none)\n")

    # Compute interactions in emergency mode (emergency=True)
    inter = all_interactions(live_orgs(orgs, emergency=True), pool)

    # Collect the label per resource for each disclosure level.
    labels = {}
    for lv in ("full", "coarse", "none"):
        view = both_views(inter, CAPACITY, pool, visible=lv)
        for r, v in view.items():
            labels.setdefault(r, {})[lv] = v["label"]

    print(f"{'resource':10s} | {'full':>6s} | {'coarse':>6s} | {'none':>6s} | shift")
    print(f"{'-'*10:10s}-+-{'-'*6:6s}-+-{'-'*6:6s}-+-{'-'*6:6s}-+------------------")
    for r in sorted(labels):
        row = labels[r]
        seq = f"{row['full']} -> {row['coarse']} -> {row['none']}"
        print(f"{r:10s} | {row['full']:>6s} | {row['coarse']:>6s} | "
              f"{row['none']:>6s} | {seq}")

    # --- read-out: dynamically derive a one-sentence diagnosis per resource ---
    # The diagnosis depends only on the shape of the row (the three labels), so it stays correct if MENU is changed.
    print("\nRead-out:")
    for r in sorted(labels):
        row = labels[r]
        full, coarse, none = row["full"], row["coarse"], row["none"]
        diagnosis = diagnose_row(full, coarse, none)
        print(f"  - '{r}': {full} -> {coarse} -> {none}.  {diagnosis}")


def diagnose_row(full, coarse, none):
    """
    Return a plain-language interpretation of one row of the summary table.
    The rule is mechanical: the row's `full` label is the ground truth (best case),
    and the read-out describes how each subsequent level departs from it.
    New cases fall through to a generic descriptor so the function never crashes if MENU is changed.

    :param full: (no privacy, best‑case ground truth for the semantic detector)
    :param coarse: (staleness hidden, other fields visible).
    :param none: (all goals hidden from semantic detector).
    """
    # If nothing ever changes, this resource is insensitive to disclosure.
    if full == coarse == none:
        if full == "TP":
            return ("A genuine conflict the federation recognises at every "
                    "disclosure level (resilient detection).")
        if full == "FP":
            return ("A persistent surface false alarm at every level "
                    "-- overload without a semantic violation.")
        if full == "FN":
            return ("A persistent latent conflict the surface never sees, "
                    "regardless of disclosure -- relies on full SAT view.")
        if full == "TN":
            return "Quiet at every level -- no conflict detected."
    # Otherwise describe the degradation step by step.
    parts = []
    if full == "TP" and none == "FP":
        parts.append("genuine conflict at full/coarse; collapses to false alarm "
                     "under none, because the semantic view loses every cue.")
    if full == "FN" and coarse in ("TN", "FP"):
        parts.append("the LATENT conflict at full is SILENTLY HIDDEN by coarse "
                     "disclosure -- the federation now thinks 'all clear'.")
    if full == "TN" and coarse != "TN":
        parts.append("coarsening introduces a SPURIOUS semantic alarm -- a "
                     "false positive from over-projection.")
    if not parts:
        # generic fallback for any shape we did not name explicitly
        parts.append(f"label shifts {full} -> {coarse} -> {none}.")
    return "  ".join(parts)


if __name__ == "__main__":
    orgs, pool = organization_generator()
    print("resources:", pool)
    print("capacities:", CAPACITY, "\n")
    for o in orgs:
        print_goal_model(o)

    # Run the SimPy simulation under each disclosure level so we can see the
    # per-resource labels SHIFT across full / coarse / none.
    # The interesting row is 'ais_feed': FN under full -> TN under coarse (the latent conflict
    # is hidden by the projection) -> invisible under none.
    for visible in ("full", "coarse", "none"):
        print("\n" + "=" * 70)
        print(f"  SimPy run with visible={visible!r}")
        print("=" * 70)
        env = simpy.Environment()
        env.process(port(env, orgs, pool, visible=visible))
        env.run()

    summary_table(orgs, pool)
