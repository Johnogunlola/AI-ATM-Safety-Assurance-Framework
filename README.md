# AI-ATM-Safety-Assurance-Framework
Assurance-centred framework and synthetic demonstrations for AI in air traffic management: conflict resolution, speech-to-intent, ACAS-style neural approximation, U-space forecasting and runtime gating.

### Architectural innovations, regulatory frameworks and algorithmic safety assurance

![Python](https://img.shields.io/badge/python-3.x-blue)
![Domain](https://img.shields.io/badge/domain-Air%20Traffic%20Management-0b5394)
![Focus](https://img.shields.io/badge/focus-AI%20safety%20assurance-purple)
![Evidence](https://img.shields.io/badge/evidence-synthetic%20demonstrations-orange)
![Status](https://img.shields.io/badge/status-research%20manuscript-informational)

> An assurance-centred research framework for AI in air traffic management (ATM). It links four technical modules (multi-agent conflict resolution, context-aware speech-to-intent, neural approximation of collision-avoidance tables, and graph-based U-space capacity prediction) to one safety-case structure, and tests the ideas with five seeded, fully synthetic demonstrations.

> ## ⚠️ Research integrity notice
> **Every number in this repository comes from seeded toy simulations, not from real aviation data.** They are not measurements from BlueSky, operational aircraft tracks, ATCO2 radio recordings, a genuine ACAS Xu reference table, certified systems or air traffic controllers. They show feasibility and expose trade-offs. They do **not** establish the research questions, aviation safety, or readiness for certification or operational use. No trained MARL agent, real ASR/NLU system, formal solver or human-participant study has been run. See [Evidence status](#evidence-status).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Evidence Status](#evidence-status)
- [Objectives](#objectives)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Key Insights](#key-insights)
- [Conclusion](#conclusion)
- [Roadmap](#roadmap)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Key References](#key-references)
- [Citation](#citation)
- [Author](#author)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Background.** ATM is moving toward networked, trajectory-centred operations that must handle conventional aircraft, uncrewed systems and advanced air mobility. AI has been studied for conflict detection and resolution (CD&R), air-ground speech understanding, airborne collision avoidance and airspace-capacity estimation. Good accuracy at module level does not establish operational safety. Learning systems can fail under distribution shift, give advisories that are hard to interpret, or interact badly with human operators and deterministic safety nets.

**The problem.** The central gap is between what AI subcomponents have been reported to do and the evidence needed to use them safely in coupled, human-supervised ATM systems. The question is not "which model performs best?" but "which claims about performance, safe abstention, human oversight and bounded behaviour can be supported by reproducible evidence?"

**What this project does**

- Proposes a **federated assurance architecture**: shared data provenance, decision audit, uncertainty handling and safety gating, with domain-specific algorithms and approvals instead of one monolithic "AI controller".
- Specifies a **design-science methodology** with matched baselines, explicit operational constraints, formal property checking, calibrated abstention, human-factors evaluation and auditable evidence.
- Poses **five research questions** and **four testable propositions** across the five domains.
- Runs **five seeded synthetic demonstrations** that illustrate the evaluation pipeline and show where headline metrics hide safety-relevant failures.
- Provides a **claims–evidence–gaps register** and a staged roadmap from demonstration to assurance-ready research.

**Who it is for.** ATM and safety researchers, aviation-AI practitioners, assurance and certification specialists, and students looking for a transparent template for evaluating learning-enabled safety-critical systems.

**Tech stack.** Python, NumPy, SciPy, scikit-learn, PyTorch, NetworkX, Matplotlib.

<img width="2386" height="1220" alt="fig1_architecture" src="https://github.com/user-attachments/assets/da943808-7c7c-49a1-8a89-0dfdaa18a13b" />

*Proposed modular ATM-AI architecture. Cross-domain interfaces share evidence and monitoring functions, while domain-specific operational control stays separated.*

---

## Evidence Status

The manuscript labels its evidence in three tiers, and this README follows the same convention.

| Tier | Meaning | Status here |
|---|---|---|
| **E0** | Established literature and regulatory context | Cited, not re-tested |
| **E1** | Original computed outputs from self-contained **synthetic** tasks | ✅ Executed, but built on constructed equations and synthetic inputs |
| **E2** | Proposed confirmatory tests (BlueSky + trained MARL, real VHF audio, authorised ACAS Xu reference, true spatiotemporal GNN, qualified controller studies) | ❌ **Not executed** |

| Workstream | Executed E1 evidence | Unavailable E2 test | Interpretive status |
|---|---|---|---|
| RQ1: CD&R | 140 planar encounter scenarios per strategy; 3 heuristics | BlueSky + genuinely trained MARL / robustness suite | Partial architecture stress test |
| RQ2: Speech | 5,400 generated symbolic messages; 3 acceptance rules | ATCO2 VHF audio, real ASR/NLU, roles, accents, true WER | Selective-classification proxy only |
| RQ3: ACAS | 19,000 surrogate train states; 10,000 test; 24,705-point mesh | Licensed ACAS Xu values + formal continuous verification | Neural approximation feasibility only |
| RQ4: U-space | 4 synthetic 15-node networks; 88 held-out periods each | Operational network, true spatiotemporal GNN, downstream simulation | Synthetic forecast benchmark only |
| RQ5: Assurance | 6,000 scripted gate requests; hazard trace table | Independent safety case, HIL, qualified ATCO study | Functional logic demonstration only |

**Regulatory status as stated in the manuscript (verified 11 October 2026; re-check before relying on it).** EASA's AI Roadmap 2.0 and Concept Paper Issue 2 are published. Proposed Issue 3 (June 2026) is a consultation draft, not a binding rule. EUROCAE ED-324 / SAE ARP6983 was listed as a draft with publication targeted for 31 December 2026, so no claim of conformance is made. DO-178C (airborne) and DO-278A/ED-109A (CNS/ATM) remain applicable depending on system boundary.

---

## Objectives

**Aim.** To design and critically evaluate a modular, assurance-centred AI architecture for ATM decision support, and to establish reproducible experimental and human-factors evidence for the safety, reliability, usability and interoperability of its main algorithmic components.

**Objectives**

| # | Objective |
|---|---|
| **O1** | Benchmark safety-constrained MARL against transparent kinematic and optimisation-based CD&R baselines across traffic densities and disturbances |
| **O2** | Design and evaluate context-aware ASR/NLU that extracts ATC clearance slots, communicates uncertainty and blocks unverified FDPS transactions |
| **O3** | Quantify the accuracy–memory–latency trade-off in neural approximation of ACAS Xu-style decision tables and formally analyse selected safety properties |
| **O4** | Benchmark graph-based predictors and constrained capacity decisions for representative U-space networks |
| **O5** | Assess cross-module assurance evidence, fallback mechanisms, controller acceptance and workload under a traceable human-AI teaming protocol |

**Research questions**

1. **RQ1.** How do MARL architectures compare with classical geometric and optimisation-based methods for complex multi-aircraft conflicts as density and uncertainty increase?
2. **RQ2.** Which acoustic decoding, phraseology-constrained understanding and contextual validation mechanisms best reduce safety-critical clearance errors in noisy VHF communications, and at what coverage and abstention trade-off could a sub-1% command error rate be approached?
3. **RQ3.** How far can high-dimensional ACAS Xu-style policies be approximated by neural networks while preserving decision fidelity, bounding latency and memory, and satisfying verifiable properties on defined input regions?
4. **RQ4.** How do temporal GNNs compare with statistical and non-graph baselines for predicting corridor and vertiport congestion and informing constraint-respecting capacity allocation in high-density U-space scenarios?
5. **RQ5.** Which combination of data qualification, formal property checking, runtime monitors, explanations and human supervisory controls gives an auditable assurance argument aligned with EASA's *published* guidance and kept distinct from draft provisions?

**Pre-specified propositions** (each to be rejected, revised or qualified if the evidence contradicts it)

- **P1.** Safety-constrained MARL can reduce inefficiency in complex encounters without a meaningful increase in loss-of-separation (LoS) rate.
- **P2.** Context-aware decoding can improve exact clearance-frame accuracy under channel distortion, although stricter confidence gating will reduce automatic coverage.
- **P3.** A neural approximation can shrink the inference footprint while keeping policy disagreement low on nominal data, but residual disagreement and proof coverage will be nonzero unless independently established.
- **P4.** Temporal graph models may improve congestion forecasting when connectivity matters, but simpler baselines may stay competitive when topology is fixed or observations are sparse.

**Contributions** (design contributions to be evaluated, not established empirical advances)

1. A common but modular architecture with unambiguous machine/human authority boundaries.
2. A cross-domain protocol that pairs ordinary model metrics with safety-weighted, out-of-distribution and abstention-aware metrics.
3. A claim–argument–evidence scheme that separates mathematical proof, simulation evidence and operational approval.

**Scope and delimitations.** Simulation-based ground decision support (CD&R and speech-to-intent), an offline research approximation of airborne collision-avoidance logic, and model-based U-space capacity support. **Out of scope:** live ATC operations, transmitting real clearances, modifying certified avionics, integration with an operational flight-data processing system (FDPS), and any certification claim. Separation minima are scenario inputs, not universal constants.

---

## Data Sources

### Data used in the executed demonstrations (all synthetic)

Nothing was downloaded or preprocessed from operational sources. All datasets are generated by seeded scripts (master seeds **26011–26018**).

| Work package | Generation specification | Saved evidence |
|---|---|---|
| **A: 2-D encounter suite** | 35 matched seeds for each *n* ∈ {5, 10, 20, 30} aircraft; 12-minute stepwise simulation; steering set 0°, ±10°, ±20°, ±35° | `encounters.csv`; Figs 4.1–4.2 |
| **B: token corruption** | 1,800 items per severity; corruption probability 0.045 / 0.11 / 0.24; error-type split syntax / context / plausible = 0.28 / 0.34 / 0.38 | `synthetic_commands.csv`; Fig 4.3 |
| **C: toy action-cost classifier** | 19,000 train / 10,000 test states; range U(0, 15) nmi, height U(−2400, 2400) ft, closure U(0, 8) nmi/min; MLP (30, 20) | `results.json`; Fig 4.4 |
| **D: synthetic U-space** | Four 15-node Watts–Strogatz graphs, 360 steps; train 215, skip 55, test 88 periods | `uspace_seeds.csv`; Figs 4.5–4.6 |
| **E: dispatch smoke test** | 6,000 requests; class probabilities normal / grammar / context / unsafe / timeout = 0.73 / 0.07 / 0.08 / 0.07 / 0.05 | `results.json`; Table 4.6 |

### Data planned for confirmatory (E2) studies

| Need | Proposed source | Conditions |
|---|---|---|
| Fast-time CD&R simulation | [BlueSky ATC simulator](https://research.tudelft.nl/en/publications/bluesky-atc-simulator-project-an-open-data-and-open-source-approa/) (open source) | Held-out geometry families; alternative propagator for robustness |
| Air-ground speech | [ATCO2 corpus](https://arxiv.org/abs/2211.04054) | Subject to access terms; split by session, channel and speaker; dual-annotator slot labelling |
| ACAS-style benchmark | Authorised ACAS Xu research benchmark or licensed derivative | If none is lawfully available, use a clearly labelled "ACAS-inspired surrogate" and limit conclusions |
| U-space network | Openly specified graph of vertiports, junctions and corridors | Stylised networks cannot establish safety of a real allocation service |

**Governance.** Any real ATC audio needs a rights review, de-identification, secure access and ethics approval. Synthetic generation stays the reproducible default.

---

## Methodology

### Research design

The study follows **design science research** (Hevner et al.) in five phases: (i) hazard and requirement analysis, (ii) dataset and scenario qualification, (iii) baselines and AI modules, (iv) matched simulation, stress testing and formal property analysis, (v) assurance-case synthesis. Iteration is allowed during development, but final test sets and primary endpoints stay locked.

<img width="2372" height="931" alt="fig2_research_design" src="https://github.com/user-attachments/assets/6acccf86-936c-4e60-a65c-59db23b0491d" />


### Architecture and authority boundary

Four planes: **data and context → model inference → independent assurance → human-facing output**. Every input carries a timestamp, source, quality flag, rights status and operational design domain (ODD) identifier. Modules emit candidate actions with confidence metadata. A separate safety controller applies rule checks, consistency constraints, rate limits and admissibility tests before anything reaches a human display or a non-operational sandbox. The gate **fails closed** on missing context, expired data or monitor errors. Fallback means keeping established manual procedures, never autonomously issuing an alternative clearance. An audit trail records input references, model/version hashes, proposed and rejected outputs, and human decisions.

### Evaluation matrix (pre-registered design)

| RQ | Primary comparison | Principal endpoints | Mandatory stress / ablation |
|---|---|---|---|
| RQ1 | B0/B1 vs M1/M2/M3 | LoS per 1,000 flight-hours; delay; p99 latency | Novel encounters, disturbances, safety-gate removal |
| RQ2 | A0 vs A1 vs A2 | Accepted critical-slot error, coverage, frame error rate | VHF noise, accent, new callsigns, context removal |
| RQ3 | Reference Q/policy vs neural models | Action disagreement; verified-property rate; memory/latency | Decision boundaries, input perturbation, quantisation |
| RQ4 | Seasonal / tree / temporal vs GNN | Feasible throughput, violation count, congestion | Closure shift, topology ablation, demand spikes |
| RQ5 | Human interface conditions | Error acceptance; TLX; override success | Explanation removal, uncertainty masking, latency faults |

### Work packages

**A. Conflict detection and safety-constrained MARL (RQ1)**

| Model | Description |
|---|---|
| **B0** | Kinematic closest-point-of-approach (CPA) alerts with a transparent greedy resolution |
| **B1** | Deterministic finite-horizon constrained search / mixed-integer or heuristic optimiser, same action set and time budget |
| **M1** | Unconstrained MARL policy (centralised training, decentralised execution, attention or permutation-invariant neighbour encoding) |
| **M2** | M1 plus a deterministic runtime safety filter |
| **M3** | M2 plus preference alignment from curated controller demonstrations, if legitimately available |

Separating M1–M3 attributes benefit to the policy rather than to the safety enclosure. Horizontal and vertical separation are checked as a joint condition against the applicable minima, never collapsed into one Euclidean distance.

**B. Context-aware voice-to-intent (RQ2).** Pipeline: voice activity detection → optional denoising → domain-adapted acoustic encoder → beam decoding → phraseology/context reranking → speaker-role attribution → slot extraction → transactional validation. Three experiments isolate each contribution: **A0** generic acoustics, **A1** fine-tuned ASR with domain constraints, **A2** A1 plus context-aware NLU and abstention. Pilot readbacks must not be treated as new controller instructions. No system may automatically change an operational FDPS.

<img width="2363" height="931" alt="fig3_speech_pipeline" src="https://github.com/user-attachments/assets/605731c9-a502-498f-9cd5-839813874c4c" />


**C. ACAS Xu-style neural approximation and verification (RQ3).** Train an approximator on benchmark state–action pairs with stratified holdouts including advisory-boundary states. Report action disagreement, worst-case regret, parameters, memory and p99 latency. Formal analysis uses SMT-based tools (Reluplex / Marabou) on predefined input boxes with a **three-valued verdict: proved / counterexample / unknown-timeout**, plus property coverage. A timeout is not evidence that a property holds or fails.

**D. Graph-based U-space capacity prediction (RQ4).** Time-indexed directed graph with node features (arrival demand, queue length, service rate, weather, neighbour occupancy) and edge features (traversal time, throughput limit, availability). Temporal GNNs are compared with historical average, seasonal-naïve, gradient-boosted trees and temporal neural baselines under rolling-origin evaluation. Predictions feed a constrained optimiser, and comparisons use *realised* throughput, congestion minutes and capacity-limit breaches, not RMSE alone.

### Cross-cutting assurance and human evaluation (RQ5)

- **Hazard-based safety argument** covering missed separation alert, impermissible resolution, wrong-aircraft speech association, corrupted altitude/heading, unsafe approximation boundary, overallocated corridor, stale context, monitoring outage and controller automation bias. The top-level claim is deliberately modest: *under the documented simulation ODD, the module applies specified constraints and transparently degrades under detected faults.*
- **Stress and distribution shift:** correlated surveillance dropouts, inaccurate winds, delayed pilot responses, noisy callsigns, overlapping VHF transmissions, out-of-vocabulary waypoints, out-of-range density, corridor closures.
- **Human factors (not yet run):** counterbalanced within-subject simulator study with manual, unexplained AI, explained AI and abstaining AI conditions, including deliberately wrong recommendations. NASA-TLX for workload. Power analysis sets the sample size, and non-controller results are labelled usability evidence.

### Statistical approach

Paired scenario seeds; cluster-aware bootstrap intervals at scenario level; one primary comparison per RQ with multiplicity control on secondary claims; non-inferiority only with an a-priori hazard-rate margin; rare-event rates with exposure denominators. Locked test sets, version hashes and seed lists support reproducibility.

### Decision gates

1. Data legitimacy and scenario fidelity → 2. Baseline reproducibility → 3. Module-level safety and robustness (mandatory failure analysis) → 4. Cross-interface integration and human oversight → 5. Assurance-case review. Failing a gate triggers redesign or narrower claims, never automatic advancement.

---

## Evaluation Metrics

| Area | Metrics | Why |
|---|---|---|
| **CD&R** | New LoS entries; events per 1,000 aircraft-hours; % episodes with LoS; median minimum separation; manoeuvre count; remaining distance to goal | Counts alone can improve while worst-case separation stays poor |
| **Speech** | **Coverage**, **selective risk** (error among accepted), unresolved-command rate; Wilson intervals. Planned: WER, exact-frame error, critical-slot error | Reporting conditional error without coverage rewards a system that rejects everything |
| **ACAS surrogate** | Held-out action agreement; grid agreement; worst-case regret; parameter memory | Average fidelity can hide advisory-boundary mismatches |
| **U-space** | RMSE, MAE, overload recall, false alerts per graph | RMSE alone can miss rare overloads |
| **Gate** | Cases shown vs abstained per category | Checks the routing logic only |

$$
R_{\text{LoS}} = \frac{1000 \cdot N_{\text{new LoS}}}{\sum_{s}\, n_s\,T_s / 60}
\qquad
\text{Coverage} = \frac{\sum_i a_i}{N}
\qquad
\text{SelectiveRisk} = \frac{\sum_i a_i e_i}{\sum_i a_i}
$$

Here a LoS entry is a previously non-conflicting pair first dropping below 5 nmi horizontal separation at a sampled step (re-entries are counted again), *a<sub>i</sub> = 1* if frame *i* is accepted, and *e<sub>i</sub> = 1* if its meaning is corrupt. Selective risk is **undefined**, not zero, when nothing is accepted.

**Runtime gate:** an item passes only if all four checks hold, otherwise it is abstained for review:

$$
\text{PASS} = G \wedge C \wedge S \wedge T
$$

(grammar validity, context consistency, action-envelope check, execution-time budget).

**Zero-failure caution:** observing no failures over *T* exposure units bounds the 95% upper rate at about

$$
\text{Upper}_{95}\bigl(\text{rate}\mid 0\text{ failures}\bigr) \approx -\ln(0.05)/T \approx 3/T
$$

which is not proof of zero risk.

---

## Results

> All results below are **E1 synthetic demonstration estimates**. They are not aircraft safety risk probabilities.

### RQ1: Conflict resolution under density stress

35 matched episodes per cell, 12 minutes each, co-altitude convergent geometry. Values are new LoS entries (events per 1,000 aircraft-hours in brackets).

| Aircraft | No intervention | Pairwise heuristic | Longer-horizon heuristic | Episodes with LoS (none / pairwise / longer) | Median min. separation, nmi (none / pairwise / longer) |
|---|---|---|---|---|---|
| 5 | 318 (9,086) | 68 (1,943) | **5** (143) | 100% / 91.4% / 11.4% | 0.71 / 4.77 / 5.42 |
| 10 | 1,411 (20,157) | 243 (3,471) | **42** (600) | 100% / 100% / 74.3% | 0.24 / 3.77 / 4.58 |
| 20 | 6,026 (43,043) | 828 (5,914) | **289** (2,064) | 100% / 100% / 100% | 0.10 / 2.74 / 2.92 |
| 30 | 13,808 (65,752) | 1,853 (8,824) | **777** (3,700) | 100% / 100% / 100% | 0.08 / 2.18 / **1.85** |

- The longer-horizon heuristic cut LoS entries versus no intervention by 98.43%, 97.02%, 95.20% and 94.37% at 5, 10, 20 and 30 aircraft. Paired 95% bootstrap intervals against the pairwise rule exclude zero at every density (for example −1,800 [−2,171, −1,429] per 1,000 h at n = 5).
- **Risk reduction is not hazard elimination.** At 20 and 30 aircraft every episode still has at least one LoS event. At 30 aircraft the longer-horizon rule has *fewer* entries than the pairwise rule but a *worse* median minimum separation (1.85 vs 2.18 nmi).
- **Efficiency cost:** median turns per episode rise from 6 (n = 5) to 113 (n = 30), and the average remaining distance to goal after 12 minutes at n = 30 is 52.67 nmi versus 30.43 nmi for straight-line flight.

<img width="1624" height="838" alt="fig4_1_encounter_tracks" src="https://github.com/user-attachments/assets/35073003-774d-4dee-a90d-3360478a447a" />

<img width="1615" height="817" alt="fig4_2_los_rates" src="https://github.com/user-attachments/assets/00640658-5f09-4aba-92fd-e9e91110e05c" />


### RQ2: Contextual validation and selective abstention

1,800 synthetic message-status records per corruption stratum.

| Corruption | Gate | Accepted | Wrong accepted | Coverage | Error if accepted | Unresolved |
|---|---|---|---|---|---|---|
| Mild | Accept all | 1,800 | 77 | 100.00% | 4.28% | 0.00% |
| Mild | Syntax check | 1,777 | 54 | 98.72% | 3.04% | 1.28% |
| Mild | **Context + abstain** | 1,493 | **3** | 82.94% | **0.20%** | 17.06% |
| Moderate | Accept all | 1,800 | 192 | 100.00% | 10.67% | 0.00% |
| Moderate | Syntax check | 1,738 | 130 | 96.56% | 7.48% | 3.44% |
| Moderate | **Context + abstain** | 1,413 | **18** | 78.50% | **1.27%** | 21.50% |
| Severe | Accept all | 1,800 | 449 | 100.00% | 24.94% | 0.00% |
| Severe | Syntax check | 1,671 | 320 | 92.83% | 19.15% | 7.17% |
| Severe | **Context + abstain** | 1,209 | **41** | 67.17% | **3.39%** | 32.83% |

Wilson 95% intervals for the combined gate: 0.07–0.59% (mild), 0.81–2.00% (moderate), 2.51–4.57% (severe). These cover generator sampling only.

<img width="1634" height="817" alt="fig4_3_selective_risk_coverage" src="https://github.com/user-attachments/assets/b5795239-8a68-45e2-9158-4645aa2b239a" />


### RQ3: Neural approximation of an ACAS-*inspired* cost surface

The surrogate is a constructed three-action (descend / maintain / climb) cost surface over horizontal range, altitude difference and closure rate. It is **not** ACAS X logic.

| Endpoint | Result | Interpretation |
|---|---|---|
| Held-out action agreement | **99.18%** of 10,000 (Wilson 98.98–99.34%) | Agreement with an artificial reference, not aircraft safety |
| Grid decision agreement | 98.99% of 24,705 points | **249 discrete disagreements remain** |
| Worst observed regret | 0.7545 toy cost units | No validated hazard calibration |
| Reference representation | 296,460 bytes (3 float32 values × 24,705 states) | Selected toy grid only |
| MLP parameter storage | 6,424 bytes (803 float64 parameters) | Excludes software, activation and preprocessing overhead |
| Indicative ratio | 46.15× | **Not** a like-for-like avionics memory benchmark |

No formal solver was invoked and no proof certificate exists. The grid scan is finite enumeration, not verification.

<img width="1937" height="798" alt="fig4_4_decision_regions" src="https://github.com/user-attachments/assets/7ca99727-b095-40ec-993f-769c8e75ee93" />


### RQ4: Graph-informed forecasting in a stylised U-space

Four synthetic 15-node corridor networks, 88 test periods each. Standard deviation is across the four network seeds.

| Method | Mean RMSE ± SD | Mean MAE | Overload recall | False alerts / graph |
|---|---|---|---|---|
| Persistence | 3.138 ± 0.084 | 2.473 | **62.58%** | 41.25 |
| Local ridge | 2.969 ± 0.082 | 2.350 | 46.41% | 16.00 |
| **Graph-aware ridge** | **2.863 ± 0.080** | **2.286** | 53.22% | 18.75 |
| Graph-feature neural net | 2.924 ± 0.079 | 2.333 | 43.73% | 12.75 |

Graph-aware ridge has about 8.8% lower RMSE than persistence and about 3.6% lower than local ridge. The graph-feature neural net takes precomputed neighbour aggregates, so it is **not** a true message-passing GNN. Graph topology entered the data-generating equation by construction.

<img width="1900" height="807" alt="fig4_5_node_load" src="https://github.com/user-attachments/assets/4dcbf7fd-dcf7-42ef-8896-3c6d027286a4" />

<img width="1596" height="760" alt="fig4_6_rmse_by_method" src="https://github.com/user-attachments/assets/b98c6122-357e-4d5d-b09d-44d1a45a875a" />


### RQ5: Runtime gate smoke test

| Synthetic input category | Cases | Shown in mock interface | Abstained for review |
|---|---|---|---|
| Normal | 4,409 | 4,409 | 0 |
| Context mismatch | 495 | 0 | 495 |
| Out of grammar | 402 | 0 | 402 |
| Timeout | 294 | 0 | 294 |
| Unsafe action | 400 | 0 | 400 |
| **Total** | **6,000** | **4,409** | **1,591** |

Zero escaped faults is **tautological**: the invalid classes are encoded in the same routine the gate checks. It shows the conditional logic behaves as coded, not that the gate can detect novel hazards. No controller was recruited and no workload, acceptance or response-time data exist.

<img width="2177" height="814" alt="fig4_7_fail_to_review" src="https://github.com/user-attachments/assets/b0f9c4bc-d0df-4562-835b-7258964d1da2" />


### Evidence-calibrated answers

| Research question | What can be concluded now | What cannot be concluded |
|---|---|---|
| **RQ1** MARL vs geometry | Longer-lookahead steering reduces entries versus simpler toy geometric policies, yet fails at high density | Nothing about trained MARL, real separation assurance or certification |
| **RQ2** VHF to intent | Context and confidence gates lower the synthetic wrong-accepted rate while cutting coverage | No evidence on VHF WER, ATCO2 performance or a calibrated real <1% critical-command error |
| **RQ3** ACAS Xu compression | A small MLP imitates a contrived cost surface well but leaves grid mismatches | No validated ACAS Xu compression result or continuous formal proof |
| **RQ4** GNN and low-altitude demand | Neighbour features improve RMSE on synthetic diffusion networks; the overload-recall trade-off persists | No comparison with a trained spatiotemporal GNN or real U-space operations |
| **RQ5** Assurance and teaming | A design and claims register set operational boundaries; a mock gate executes scripted rejection | No independent monitor assurance, ATCO workload evidence or regulatory certification |

---

## Key Insights

**The headline lesson: a favourable headline metric can conceal a safety-relevant failure.** In all four computational domains, optimising one endpoint created or hid a different trade-off.

| Domain | Headline metric looks good | Hidden problem |
|---|---|---|
| **CD&R** | LoS entries fall 94–98% | Every episode at 20 and 30 aircraft still has LoS; worst-case separation can get *worse*; manoeuvre burden explodes |
| **Speech** | Accepted-frame error falls to 0.20% | The error is moved into a review queue (up to 32.8% unresolved), not corrected; sub-1% holds only in the mild slice |
| **ACAS surrogate** | 99.18% action agreement | 249 grid points still disagree, and agreement near an advisory boundary matters more than agreement far from it |
| **U-space** | RMSE drops about 8.8% | Overload recall falls (53.2% vs 62.6% for persistence), so more real overloads are missed |
| **Runtime gate** | Zero escaped faults | Faults were scripted by the same routine, so the result is tautological |

**Methodological takeaways**

1. **Report coverage with error.** Conditional error without coverage rewards over-abstention.
2. **State denominators.** Pair exposure grows quadratically with aircraft count while aircraft-hours grow linearly, so event rates rise with *n* partly by construction.
3. **Separate three kinds of neural-network evidence:** numerical approximation error, action disagreement with a reference, and satisfaction of a safety property over a bounded region. Use a three-valued verification outcome (proved / counterexample / unknown).
4. **Evaluate forecasts by their downstream decision**, not just RMSE.
5. **Never fabricate human-factors results.** Workload and acceptance numbers depend on observed human behaviour, so the manuscript records an evidence gap instead.
6. **A penalty weight is not a safety guarantee.** Hard invariants must be enforced independently of the reward.

**Cross-domain failure pattern.** Aggregate optimisation can mask tail hazards at a system *interface*. The proposed interface contract specifies sender and receiver identity, units and ranges, timestamp and freshness, confidence or abstention, hard action constraints, independent override with safe degradation, and transaction logging.

<img width="1998" height="601" alt="fig5_1_evidence_pathway" src="https://github.com/user-attachments/assets/ce15276c-f0ad-42e1-84c6-04558631baad" />


---

## Conclusion

**Summary.** An accurate or apparently efficient learning algorithm is not, on its own, a sufficient basis for safety-critical ATM decision support. The defensible contribution is an **assurance-centred architecture and evaluation discipline**: every AI function operates within a defined ODD, is judged on risk-relevant outcomes against credible baselines, communicates uncertainty and abstention, is bounded by independent action constraints, preserves human authority and generates traceable evidence. This is a research-design and feasibility contribution. It is not a claim of algorithmic superiority, certification readiness or deployable software.

### Claims–evidence–gaps register

| Claim | Current E1 evidence | Missing evidence / gate |
|---|---|---|
| C1: Model quality valid in stated ODD | Synthetic methods, fixed scripts, held-out toy samples | Source-data qualification, leakage audit, airspace realism |
| C2: Hazard control independent of AI | Mock gate logic and comparator heuristics | Independent monitor, physical envelopes, adversarial inputs |
| C3: Approximation meets defined properties | Discrete surrogate grid agreement | Marabou/Reluplex continuous proof, real benchmark |
| C4: Human remains informed and authorised | Design-only human review state | Qualified ATCO human-in-the-loop trial, usability and override validation |
| C5: Compliance argument auditable | Traceable chapter evidence and cited guidance | Standards gap assessment, authority review, complete safety case |

No row currently supports certification or operational release.

### Limitations

- **Construct validity.** The 2-D co-altitude geometry with one-minute sampling, symbolic text corruption, hand-built cost surface, synthetic corridor graphs and scripted gate are all deliberate simplifications. They are the central limitations, not footnotes.
- **No trained MARL, no real ASR, no solver, no true GNN, no human study.**
- **Internal validity.** Generators, penalty weights, the 0.77 confidence cut-off and surrogate form were chosen by the author. One network initialisation and one data law were used. Only four U-space replications, and the graph dependence is built into the generator.
- **Sampling.** LoS entries between one-minute samples can be missed, and one large conflict can create many pair entries.
- **External validity.** None for operations. No result transfers to commercial operations without realistic simulation fidelity, data rights, independent review and regulator engagement.
- **Not independently replicated or pre-registered.** No significance tests are claimed.
- **Scope.** The five questions span subfields that each warrant their own paper. The integrated contribution is best framed as a design-and-validation architecture backed by feasibility demonstrations.

### Recommendations

1. **Define independent safety invariants first**, then optimise performance. Record violations as primary endpoints.
2. **Upgrade data and reproducibility:** use BlueSky, lawful ATC audio (e.g. eligible ATCO2 subsets), an authorised ACAS reference or a labelled surrogate, and varied network geometries. Publish manifests, immutable splits, seeds and environment specs.
3. **Make false acceptance, edge hazards and tails first-class outcomes**, with confidence bounds and exposure denominators.
4. **Validate human authority empirically** with an ethics-approved study that includes deliberately wrong advice, and aim for *calibrated* reliance rather than maximum acceptance.
5. **Engage safety authorities and system owners early**, and treat DO-178C and DO-278A/ED-109A as non-interchangeable.

---

## Roadmap

Durations are deliberately omitted because access, approvals and partnerships are not yet established.

| Stage | Primary research activity | Exit criterion |
|---|---|---|
| **I. Specification** | Freeze RQs, ODD, hazards, datasets, baselines, metrics and code | Independently reviewable protocol and validity checklist |
| **II. Component validation** | Train MARL and ASR/NLU; benchmark a genuine GNN; obtain an authorised ACAS reference if possible | Held-out results with baselines, CIs, negative tests and replication |
| **III. Closed-loop assurance** | Independent monitoring, fault injection, stress testing, formal properties, integrated timestamps | All safety claims traced to executed tests/proofs or declared unresolved |
| **IV. Human and institutional assessment** | Ethics-approved ATCO studies, workflow analysis, external engineering review, authority dialogue | Demonstrated authority retention, bounded workload effects, reviewable safety case |
| **V. Publication / transfer** | Domain-specific empirical papers and a validated integration paper | Claims and generalisation restricted to tested evidence |

**Targeted future studies:** (1) safety-constrained MARL in realistic encounters; (2) end-to-end speech-to-intent with calibrated selective prediction; (3) verifiable compression and proof-carrying advisory interfaces; (4) risk-sensitive U-space demand and routing under shift; (5) compositional safety cases across subsystem interfaces.

**Reproducibility checklist.** Record software versions, hardware, script hash and any discrepancies from the figures before interpreting results. Per-seed outputs are `encounters.csv`, `synthetic_commands.csv`, `uspace_seeds.csv` and `results.json`.

---

## Repository Structure

> Suggested layout, based on the saved-evidence list in the manuscript's Appendix A. Adjust to match your repository.

```
<repo-name>/
├── data/
│   └── synthetic/          # encounters.csv, synthetic_commands.csv, uspace_seeds.csv
├── results/
│   └── results.json        # Aggregated outputs for work packages A–E
├── src/
│   ├── wp_a_cdr/           # 2-D encounter suite and geometric heuristics
│   ├── wp_b_speech/        # Token corruption and acceptance gates
│   ├── wp_c_acas_surrogate/# Toy cost surface and MLP approximator
│   ├── wp_d_uspace/        # Synthetic corridor graphs and forecasters
│   ├── wp_e_gate/          # Runtime dispatch gate smoke test
│   └── run_all.py          # Driver with master seeds 26011–26018
├── images/                 # Figures used in this README
├── docs/
│   └── manuscript.docx     # Full research manuscript (Chapters 1–5)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Key References

1. SESAR 3 JU, [European ATM Master Plan 2025 Edition](https://sesar.eu/masterplan).
2. EUROCONTROL, [FLY AI Report](https://www.eurocontrol.int/publication/fly-ai-report) (2020).
3. EASA, [AI Roadmap 2.0](https://www.easa.europa.eu/en/document-library/general-publications/easa-artificial-intelligence-roadmap-20) (2023); [AI Concept Paper Issue 2](https://www.easa.europa.eu/en/document-library/general-publications/easa-artificial-intelligence-concept-paper-issue-2) (2024); [Proposed Issue 3](https://www.easa.europa.eu/en/document-library/general-publications/easa-artificial-intelligence-concept-paper-proposed-issue-3) (June 2026 consultation draft).
4. EUROCAE, [WG-114: AI in Aeronautical Safety-Related Systems](https://www.eurocae.net/working-group/wg-114/) (ED-324 listed as draft).
5. European Commission, [Implementing Regulation (EU) 2021/664 (U-space)](https://eur-lex.europa.eu/eli/reg_impl/2021/664/oj/eng).
6. J. K. Kuchar and L. C. Yang, "A review of conflict detection and resolution modeling methods," *IEEE Trans. ITS*, 2000. doi:10.1109/6979.898217
7. M. Brittain, X. Yang and P. Wei, [deep multi-agent RL for autonomous separation assurance](https://arxiv.org/abs/2003.08353) (2020).
8. J. M. Hoekstra and J. Ellerbroek, [BlueSky ATC simulator](https://research.tudelft.nl/en/publications/bluesky-atc-simulator-project-an-open-data-and-open-source-approa/) (ICRAT 2016).
9. J. Zuluaga-Gomez et al., [ATCO2 corpus](https://arxiv.org/abs/2211.04054) (2022).
10. A. Baevski et al., [wav2vec 2.0](https://papers.neurips.cc/paper_files/paper/2020/hash/92d1e1eb1cd6f9fba3227870bb6d7f07-Abstract.html) (NeurIPS 2020).
11. G. Katz et al., Reluplex (CAV 2017, doi:10.1007/978-3-319-63387-9_5) and Marabou (CAV 2019, doi:10.1007/978-3-030-25540-4_26).
12. P. Veličković et al., [Graph attention networks](https://openreview.net/forum?id=rJXMpikCZ) (ICLR 2018).
13. A. R. Hevner et al., "Design science in information systems research," *MIS Quarterly*, 2004. doi:10.2307/25148625
14. S. G. Hart and L. E. Staveland, NASA-TLX (1988); R. Parasuraman and V. Riley, "Humans and automation," *Human Factors*, 1997.
15. S. M. Lundberg and S.-I. Lee, [SHAP](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html) (2017); A. N. Angelopoulos and S. Bates, conformal prediction (2023).
16. RTCA, DO-178C; RTCA/EUROCAE, DO-278A/ED-109A.

The full numbered reference list (28 items) is in the manuscript.

---

## Citation

This is an unpublished research manuscript. If you use it, please cite it as:

```bibtex
@unpublished{ogunlola_ai_atm_assurance,
  author = {Ogunlola, John Olalere},
  title  = {{Paradigms of Artificial Intelligence in Air Traffic Management: Architectural Innovations, Regulatory Frameworks, and Algorithmic Safety Assurance}},
  note   = {Research manuscript, Chapters 1--5. Synthetic demonstrations; no operational validation},
  year   = {2026},
  url    = {https://github.com/<your-username>/<repo-name>}
}
```

---

## Author

**John Olalere Ogunlola**, University of Greater Manchester · ORCID [0009-0001-1546-1526](https://orcid.org/0009-0001-1546-1526)

**Contact:** open an issue on this repository.

---

## License

All data in this repository are synthetic.

---

## Acknowledgements

- The open-source communities behind BlueSky, NumPy, SciPy, scikit-learn, PyTorch, NetworkX and Matplotlib.
- The authors of the cited ATM, verification and human-factors literature, and the publishers of the EASA and EUROCAE guidance discussed here.
