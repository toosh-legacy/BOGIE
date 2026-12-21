# Learning guides: BOGIE as a course

Each guide explains one stage of the project: what was built, the concepts behind it, the
decisions and their alternatives, and where the model stops being true. Read them in this
order; each one assumes the ones before it. The module paths are listed in
[`docs/architecture.md`](../architecture.md).

| # | Guide | You will learn | Code |
|---|---|---|---|
| 1 | [Parts catalog and design representation](phase-1.md) | Typed part schemas, flown-rover reconstructions, compatibility rules, one-hot design encoding | `catalog/` |
| 2 | [Schematic renderer](phase-2.md) | One layout feeding both drawing and physics, centre of mass, SVG engineering views | `geometry/layout.py`, `geometry/schematic.py` |
| 3 | [Terrain and mission simulator](phase-3.md) | Seeded AR(1) terrain, rock statistics, vectorized drive/energy/thermal/stability, failure modes | `sim/` |
| 4 | [Surrogate, search and the headline experiment](phase-4.md) | Ensemble surrogates, genetic search, why naive surrogate search is over-optimistic (Run A vs Run B) | `ml/surrogate.py`, `search/genetic.py`, `search/experiments.py` |
| 5 | [Self-learning](phase-5.md) | Append-only experience log, part credit statistics, warm starts, active learning | `data/experience.py`, `search/learning.py` |
| 6 | [Self-fixing](phase-6.md) | Diagnosing failures, minimal single-slot repairs, verifying every repair by simulation | `search/fixing.py` |
| 7 | [LLM proposer and critic](phase-7.md) | Using an LLM as an untrusted advisor behind simulator checks | `search/llm.py` |
| 8 | [Beyond Mars](phase-9.md) | Planetary body catalog, new hazards (radiation, overheating, comms, motor failure), off-Mars missions | `catalog/bodies.py`, `sim/` |
| 9 | [Real terrain, physics v2, new components](phase-10.md) | HiRISE DTM routes, grousers and suspension in physics v2, avionics/navigation/steering slots | `data/external_data.py`, `sim/physics.py` |
| 10 | [Graph surrogate](gnn.md) | Message passing over the parts-assembly graph; generalizing to unseen parts | `ml/gnn.py` |
| 11 | [Calibrated uncertainty](calibration.md) | Split, normalized and Mondrian conformal intervals; temperature scaling | `ml/calibration.py` |
| 12 | [Generative design](generative.md) | Conditional VAE over designs, surrogate guidance, latent search, few-shot adaptation | `ml/generative.py` |
| 13 | [From CAD to physics](cad_physics.md) | OpenCascade B-rep to articulated MuJoCo model, route drives, the multi-fidelity loop | `geometry/cad.py`, `fidelity/` |
| 14 | [Mission runs](mission_runs.md) | Random start, surrogate vs critic part swaps, SQLite run log, recorded MuJoCo replays, live streaming | `search/run_loop.py`, `data/run_store.py`, `fidelity/trajectory.py`, `server.py` |

There is no phase-8 guide: phase 8 was packaging and the README story (see `docs/design/`).

Background reading that is not a course step:

- [`../exploration_hazards.md`](../exploration_hazards.md): every factor that can stop a rover and what BOGIE models.
- [`../data_provenance.md`](../data_provenance.md): where every physical number comes from.
- [`../data_corpus.md`](../data_corpus.md): how the training corpus is sampled and built.
