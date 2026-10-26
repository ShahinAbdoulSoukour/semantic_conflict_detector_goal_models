## Federated goal fragments

We provide the code used to produce the analyses of our paper: Goal Fragment Sharing for Coordination in Federated Data
Spaces.

The two scripts evaluate whether selectively disclosed projections of private goal models ("goal fragments") carry enough information for a federation to detect semantic conflicts on shared resources, and how much detection is lost as disclosure is coarsened.

### What is measured
 
Three conflict detectors are scored per shared resource:
 
| Detector | Information used | Role |
| --- | --- | --- |
| `surface` | total demand vs. capacity | cheap, observable baseline |
| `projection` | SMT check over goal fragments at a disclosure level | the proposed mechanism |
| `oracle` | SMT check over the complete goal models | fixed ground truth |
 
Ground truth is always the oracle, and it does **not** vary with disclosure. The
two predictors are scored against it per resource, yielding TP / FP / FN / TN and
the derived TPR, FPR and F1. A resource carrying fewer than two active goals is
not an interaction point and is excluded.
 
### Disclosure ladder
 
| Level | Disclosed | Hidden                            |
| --- | --- |-----------------------------------|
| `full` | everything (oracle-equivalent) | -                                 |
| `coarse` | exclusivity, latency bounds | freshness bound (`max_staleness`) |
| `none` | nothing | the whole goal                    |
 
`degrades_freshness` is an observable infrastructure side effect and is never
hidden by projection.
 
### Shared physics
 
Both scripts assume the same resource model, agreed across the federation:
 
```
latency   = BASE_LATENCY + LATENCY_PER_USER * nshare     # 1.0 + 1.0 * n
staleness = BASE_STALENESS * (STALENESS_REALLOC if realloc else 1)   # 5.0, x6 on reallocation
```
 
A semantic conflict is an **unsatisfiable** conjunction of the goals'
requirements under this model - not an overloaded resource. The two notions are
independent by construction, which is why the evaluation exhibits both false
alarms (contention without conflict) and latent conflicts (conflict without
contention).


### Installing the dependencies

```shell
pip install -r requirements.txt
```

### Running the experiments

```shell
python experiments_smart_port_scenario_1.py
python experiments_smart_port_scenario_2.py
```
#### Scenario 1: hand-built smart-port federation
 
A deterministic, three-organization federation (VTS, CL, EM) with explicit goal
refinement trees over four shared resources (`comms`, `berth`, `tug`,
`ais_feed`). Goals are authored so that each confusion cell occurs at least
once, which makes the surface detector's two failure modes inspectable:
 
- `berth`: contention without conflict (surface false alarm);
- `ais_feed`: conflict without contention (latent conflict), witnessed by a
  freshness bound and therefore invisible once disclosure is coarsened.
Output is printed only: the goal models, a SimPy trace across normal and
emergency phases at each disclosure level, and a per-resource summary table
showing how each verdict shifts along `full --> coarse --> none`.
 
#### Scenario 2: randomly generated federations
 
Parameterized federations with a seeded generator (`seed` 0-39), producing
`goals_per_org` goals per organization over `n_resources` shared resources.
Per-goal attributes are drawn with fixed probabilities: exclusivity 0.18,
latency bound 0.45, freshness bound 0.30, freshness degradation 0.10,
emergency-only phase 0.30; demand is uniform on [0.2, 1.0].
 
| Experiment | Function | Swept |
| --- | --- | --- |
| Detection quality vs. scarcity | `exp_scarcity_sweep` | capacity = 2.0 / sc, sc ∈ {0.3 … 1.5} |
| Robustness vs. federation size | `exp_scale_sweep` | n ∈ {3, 6, 10, 15, 20} |
| Privacy / coordination trade-off | `exp_disclosure` | `none`, `coarse`, `full` |
| Solver and detection latency | `exp_timing` | n × disclosure level |
| False-negative breakdown | `exp_false_negative_analysis` | disclosure level |
 

