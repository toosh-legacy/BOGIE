# Training corpus and real-world data

Two modules feed the learned surrogates more, and more useful, data:

* `rover_sim.datagen` builds a large simulated corpus with several sampling strategies, across every
  mission and several terrain seeds. It runs in parallel, writes shards, and can resume.
* `rover_sim.external_data` imports real terrain (HiRISE and MOLA DTMs in PDS3 format) and real
  rover traverses (MMGIS GeoJSON). It turns a DTM plus a path into a simulator `Terrain`.

## Building a corpus

```
python scripts/build_corpus.py build --size 220000 --missions all --seeds 3 --workers 12 --version c1 --gnn-committee
python scripts/build_corpus.py value --version c1          # what is the data worth?
```

`--size` is the total number of (design, mission) pairs. It is split evenly over the missions
present in `catalog/missions/` when the build starts. Every design is simulated on each of the
`--seeds` terrain seeds (seeds `0..K-1`). Output goes to `runs/corpus/<version>/`. `runs/` is
gitignored, so the corpus is never committed. Re-run the same command to resume. The plan for
each stage is saved before any simulation starts, and finished shards are skipped. The script
retries a crashed worker pool up to `--retries` times.

### Sampling strategies

| strategy | stage | what it does |
|---|---|---|
| `uniform_valid` | 0 | random part ids and knobs, keeping only designs that pass every compatibility rule (the old sampler) |
| `space_filling` | 0 | scrambled Sobol points over the continuous part-attribute space: every numeric field of every slot, log-scaled and normalised to the catalog's range, plus the two knobs. Each point snaps to the nearest catalog part per slot |
| `maximin` | 0 | greedy farthest-point selection in that attribute space, also spread away from the designs already planned |
| `boundary` | 1..R | from a valid pool, the designs whose predicted score is nearest the success/failure line (0.5) and whose predicted mode distribution has the highest entropy |
| `uncertainty` | 1..R | the largest committee disagreement: MLP-ensemble std plus \|MLP − GNN\| when `--gnn-committee` is set |
| `mode_balanced` | 1..R | an equal quota per predicted failure mode, rarest mode first, so rare modes get represented |
| `failure_mutations` | 1..R | neighbours of simulated failures: `fixing.propose_repairs` suggestions (diagnosis-guided single-slot swaps), plus random 1–2-slot swaps and knob nudges, repaired back to validity with `search.repair` |

Default mix: 30% space-filling, 10% maximin, 20% uniform, 10% boundary, 5% mode-balanced,
15% uncertainty and 10% failure mutations. The active strategies run in `--rounds` stages
(default 2). Before each stage, a quick surrogate is retrained per mission on the
corpus-so-far, using seed-averaged labels and at most 20k rows: 4 MLP members, plus a 2-member
GNN on 3k rows with `--gnn-committee`. Designs are unique per mission across all strategies and
stages.

All strategies are plain functions (`datagen.uniform_valid`, `space_filling`, `maximin`,
`boundary`, `uncertainty`, `mode_balanced`, `failure_mutations`), so search and active-learning
code can reuse them.

### Layout

```
runs/corpus/<version>/
  config.json          build arguments, FailureMode names at build time, code hash, git commit
  card.json            dataset card: rows / designs per mission, designs per strategy, rows per mode,
                       catalog version, SCORE_VERSION, git commit, code hash at start and now, throughput
  catalog.pkl          the exact Catalog used (others may edit catalog/v1 later)
  missions/<id>.json   mission snapshots
  <mission>/plan_s<k>.json        designs and strategy for stage k (written before simulating)
  <mission>/shard_s<k>_<chunk>.npz  rows: part indices, knobs, hash, strategy, stage, terrain seed,
                                    score, mode (index into config.json "modes"), margins, progress,
                                    time, energy/stability/thermal margins, fail_x, ...
  <mission>/meta.jsonl            one JSON line per row (hash, seed, strategy, stage, mode, score, shard)
```

Duplicates on (design hash, mission, terrain seed) are dropped when the card is built and again
when the corpus is loaded. Pass `--log-experience runs/experience.sqlite` to also append every
row to the SQLite `ExperienceLog`.

FailureMode has grown from 8 to 12 modes. Shards store the mode index from the build, and
`config.json` keeps the mode names. `load_corpus` maps those names onto the current `MODES`, so
old corpora still load correctly when modes are appended.

### Loading

```python
from rover_sim import datagen as dg
ds = dg.load_corpus("c1")                        # one row per (design, mission, terrain seed)
agg = dg.load_corpus("c1", aggregate=True)       # one row per (design, mission): seed-mean score/margins,
                                                 # modal mode, meta["min_score"], meta["success_frac"]
one = dg.load_corpus("c1", missions=["mars_jezero_delta_v1"])   # meta["mission"] set -> GraphEnsemble.fit works
train, val, test = dg.split_by_hash(agg)         # by design hash: no leakage across seeds or missions
cat = dg.corpus_catalog("c1")                    # the catalog the corpus was built with
```

`X` is float32 and matches `dataset.encode_inputs`: a one-hot design, then the knobs, then
`mission_features`. A multi-mission `Dataset` trains `surrogate.Ensemble` directly.
`GraphEnsemble` needs a single mission.

### Measuring what the data is worth

`build_corpus.py value` trains a 5-member MLP ensemble on three training sets:

* (a) 5k uniform rows;
* (b) 5k rows drawn from the smart strategies;
* (c) the full training split.

All three use seed-mean labels. A 3-member GNN is trained the same way on one mission, with 3k
rows in the small arms. The models are scored on two test sets, built from fresh designs that
are not in the corpus and simulated on the same seeds:

* uniform test: plain uniform valid designs;
* boundary-heavy test: the subset whose seeds disagree (0 < success fraction < 1) or whose mean
  score is in [0.35, 0.6].

Results go to `runs/summaries/corpus_value.json` and `corpus_value.png`.

## Real-world data

`catalog/external/manifest.yaml` lists the datasets. Each entry has an id, site, description,
URL, size from HTTP HEAD, licence or terms, SHA-256 (null where the archive does not publish one)
and parser.

| id | what | size |
|---|---|---|
| `hirise_dtm_jezero_002387_003798` | HiRISE DTM, Jezero, ~1 m/px | 320 MB |
| `hirise_dtm_gale_009149_009294` | HiRISE DTM, Gale (MSL landing ellipse) | 391 MB |
| `hirise_dtm_gale_001488_001752` | HiRISE DTM, Gale (lower Mt Sharp) | 360 MB |
| `mola_megdr_4ppd_topo` | MOLA global topography, 4 px/deg | 2.1 MB |
| `mola_megdr_128ppd_jezero_tile` / `_gale_tile` | MOLA 128 px/deg tiles | 130 MB each |
| `m2020_traverse`, `m2020_waypoints` | Perseverance drive path / waypoints (GeoJSON) | 1.7 / 0.6 MB |
| `msl_traverse`, `msl_waypoints` | Curiosity drive path / waypoints (GeoJSON) | 1.4 / 0.7 MB |

```
python scripts/fetch_external.py --check                    # list + confirm sizes via HEAD; downloads nothing
python scripts/fetch_external.py --ids hirise_dtm_jezero_002387_003798 --yes
```

Nothing downloads without `--yes`. Files are cached in `runs/external/<id>/`, and `fetch.json`
records the URL, size and computed SHA-256. If the manifest gives a SHA-256, it is verified.

### Parsers

* `read_pds3_label` / `parse_pds3_label` read a PDS3 ODL label, either attached to an `.IMG` or
  detached as `.LBL`. They handle comments, multi-line strings, `<unit>` values and the record
  or byte forms of the `^IMAGE` pointer.
* `read_dtm` memory-maps the image. It supports PC_REAL, IEEE_REAL, MSB/LSB integer and line
  prefix/suffix bytes. It applies SCALING_FACTOR and OFFSET, masks MISSING_CONSTANT (including the
  HiRISE `16#FF7FFFFB#` bit pattern) and values outside VALID_MIN/MAX, and converts MAP_SCALE to
  metres per pixel.
* Checked on real data: the MOLA 4 px/deg file gives −8068 to +21134 m (Hellas floor to Olympus
  Mons), and Jezero reads −2651 m. The label of the Jezero HiRISE DTM was parsed from its first
  30 kB, fetched with a range request: 11538 × 6934 PC_REAL, 1.0096 m/px.
* `read_traverse_geojson` and `lonlat_to_local_m` read MMGIS traverses. The Perseverance
  traverse has 36.7k vertices, sols 14–2072 and about 47 km of polyline length.

### DTM → Terrain

`dtm_to_terrain(dtm, path_polyline, segment_m, config, seed)` takes the path in (x east, y south)
metres from the DTM's top-left pixel. It resamples the path every `segment_m` and samples
elevation bilinearly along it:

* `slope_deg` = atan(Δz / segment) along the path;
* `side_slope_deg` = atan((z_right − z_left) / baseline), from two probes `side_baseline_m` apart
  (default 2 m, about one track width) perpendicular to the heading. Positive means the ground
  rises to the rover's right;
* `elevation_m` is relative to the start. Missing DTM cells are interpolated along the path.

Rocks, soil slip, soft patches and science stops are still procedural, generated from the
mission's `TerrainConfig` and the seed. A 1 m/px DTM resolves slopes, but not the 10–50 cm rocks
that stop wheels. Real slopes are not clipped to the config's `slope_max_deg` unless
`clip_to_config=True`. `dtm_path_stats` summarises a real path so it can be compared with a
mission's procedural parameters.

## First corpus, `c1` (2026-12-20)

* **Size:** 11 missions × 16,000 designs × 3 terrain seeds = **528,000 simulations**
  (176,000 design-mission pairs). Every mission present at build start is included, among them
  the new lunar south pole, Europa, Titan and Atacama missions. On disk it takes 171 MB.
* **Stages:** s0 and s1 were run. s2 (the second active round, +132k sims) was stopped for
  time. Re-run the same build command to add it.
* **Throughput:** 12 workers on a machine shared with other jobs (CPU at 100%). Simulation ran at
  about 330–820 sims/s. Wall time for s0+s1 was about 50 min, including serial planning (60–125 s
  per mission for the active stage). Planning has since been made faster by sampling the pool on
  the workers and using larger surrogate batches.
* **Strategies (designs):** space-filling 66k, uniform 44k, maximin 22k, uncertainty 16.5k,
  boundary 11k, failure mutations 11k, mode-balanced 5.5k.
* **Modes (rows):** SUCCESS 229k, COLD_SOAK 67k, ROCK_BLOCK 63k, ENERGY_DEATH 57k,
  SLOPE_STALL 52k, OVERHEAT 22k, RADIATION_DOSE 13k, COMMS_LOSS 9k, TIMEOUT 9k,
  MOTOR_FAILURE 5k, WHEEL_FAILURE 1.5k, TIP_OVER 0.
* **Did the strategies do what they claim?**

  | strategy | designs with mixed outcomes across seeds | designs with mean score in (0.35, 0.6) |
  |---|---|---|
  | uniform | 14% | 9% |
  | boundary | 43% | 34% |

  Failure mutations and mode-balanced lower the success share from 44% to 31%. Boundary sampling
  raises the share of rare modes from 5.0% to 8.2%. (Counts per strategy and mode are in
  `runs/corpus/c1/strategy_modes.json`.)

### Value experiment (`runs/summaries/corpus_value.json`, `.png`)

The test sets are 33,000 fresh uniform design-mission pairs and a boundary-heavy subset of 5,158.
None of them are in the corpus.

| model | train set | uniform MAE | uniform success acc / AUC | boundary MAE | boundary success acc / AUC |
|---|---|---|---|---|---|
| MLP (11 missions) | 5k uniform | 0.114 | 0.883 / 0.955 | 0.159 | 0.589 / 0.625 |
| MLP | 5k smart | 0.136 | 0.867 / 0.946 | 0.155 | 0.613 / 0.664 |
| MLP | full 141k | **0.072** | **0.939 / 0.988** | **0.111** | **0.722 / 0.796** |
| GNN (Jezero only) | 3k uniform | 0.048 | 0.952 / 0.988 | 0.056 | 0.885 / 0.936 |
| GNN | 3k smart | 0.054 | 0.949 / 0.989 | 0.056 | 0.888 / 0.939 |
| GNN | full 12.8k | **0.046** | **0.966 / 0.994** | **0.051** | **0.917 / 0.965** |

Reading:

* **Volume matters most.** The full corpus cuts MLP error by about 37% on uniform designs and
  30% on boundary designs, and boundary success AUC rises from 0.63 to 0.80.
* **Smart sampling is a trade at equal size.** It helps a little near the decision boundary
  (+2.4 points accuracy, +0.04 AUC) and costs some accuracy on typical designs (MAE 0.136 vs
  0.114), because those designs are deliberately underweighted. For the GNN it is neutral.
* **The GNN is much stronger per row than the one-hot MLP.** Its numbers are single-mission
  (Jezero), so they are not directly comparable with the 11-mission MLP.
