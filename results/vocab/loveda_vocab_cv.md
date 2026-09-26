# Vocabulary calibration -- /home/priyanshu/FreeTraining-OVSS/configs/vocab_pool_loveda.json

1669 tiles, 36 words, stride 4, published tau 0.5, subsample 10000 px/tile, seed 0

## Gates (published tau, every tile)

| vocabulary | full resolution (cache run) | stride cache | recorded eval.py |
|---|---|---|---|
| published | 47.37 | 47.38 | 47.38 ✅ |
| k1 | 40.88 | 40.89 | 40.90 ✅ |
| k3 | 45.11 | 45.12 | 45.13 ✅ |

### fold 1  (1335 calibration / 334 evaluation tiles)
    lever 2 on the published vocabulary
    stage 1: vocabulary + tau
      stage-1 pass 1: objective 51.4303
      stage-1 pass 2: objective 51.4327
      stage-1 pass 3: objective 51.4327
    stage 2: lever 2 on the chosen vocabulary
    ceiling O: vocabulary and tau chosen on the EVALUATION fold
      stage-1 pass 1: objective 52.7948
      stage-1 pass 2: objective 52.7994
      stage-1 pass 3: objective 52.7994
    V = background: other+unlabeled+clutter; building: house+rooftop+residential building; road: highway; water: water+lake; barren: barren+soil; forest: forest+woodland+trees; agricultural: farmland+agriculture
    control R : V 50.82 on the held-out subsample; random same-size subsets mean 44.10, p95 49.32
    control R+: same arity change at random, mean 43.24, p95 49.03

### fold 2  (1335 calibration / 334 evaluation tiles)
    lever 2 on the published vocabulary
    stage 1: vocabulary + tau
      stage-1 pass 1: objective 52.0490
      stage-1 pass 2: objective 52.0538
      stage-1 pass 3: objective 52.0538
    stage 2: lever 2 on the chosen vocabulary
    ceiling O: vocabulary and tau chosen on the EVALUATION fold
      stage-1 pass 1: objective 50.1827
      stage-1 pass 2: objective 50.2025
      stage-1 pass 3: objective 50.2025
    V = background: other+unlabeled+clutter; building: house+rooftop+residential building; road: highway; water: water+lake; barren: barren+soil; forest: forest+woodland+trees; agricultural: farmland+agriculture
    control R : V 48.68 on the held-out subsample; random same-size subsets mean 42.44, p95 45.97
    control R+: same arity change at random, mean 42.29, p95 47.10

### fold 3  (1335 calibration / 334 evaluation tiles)
    lever 2 on the published vocabulary
    stage 1: vocabulary + tau
      stage-1 pass 1: objective 51.2273
      stage-1 pass 2: objective 51.2549
      stage-1 pass 3: objective 51.2549
    stage 2: lever 2 on the chosen vocabulary
    ceiling O: vocabulary and tau chosen on the EVALUATION fold
      stage-1 pass 1: objective 53.2189
      stage-1 pass 2: objective 53.2277
      stage-1 pass 3: objective 53.2277
    V = background: clutter; building: house+rooftop+residential building; road: highway; water: water+lake+pond+canal; barren: barren+soil; forest: forest+woodland+trees+woods; agricultural: farmland+agriculture
    control R : V 50.72 on the held-out subsample; random same-size subsets mean 45.52, p95 50.03
    control R+: same arity change at random, mean 46.29, p95 49.78

### fold 4  (1335 calibration / 334 evaluation tiles)
    lever 2 on the published vocabulary
    stage 1: vocabulary + tau
      stage-1 pass 1: objective 51.6029
      stage-1 pass 2: objective 51.6049
      stage-1 pass 3: objective 51.6049
    stage 2: lever 2 on the chosen vocabulary
    ceiling O: vocabulary and tau chosen on the EVALUATION fold
      stage-1 pass 1: objective 52.1295
      stage-1 pass 2: objective 52.1356
      stage-1 pass 3: objective 52.1454
    V = background: other+clutter+pavement; building: building+house+rooftop+residential building; road: road+street+highway; water: water+river+lake; barren: barren+soil; forest: forest+woodland+trees; agricultural: farmland+agriculture
    control R : V 48.96 on the held-out subsample; random same-size subsets mean 44.99, p95 47.46
    control R+: same arity change at random, mean 45.31, p95 47.95

### fold 5  (1336 calibration / 333 evaluation tiles)
    lever 2 on the published vocabulary
    stage 1: vocabulary + tau
      stage-1 pass 1: objective 51.7095
      stage-1 pass 2: objective 51.7365
      stage-1 pass 3: objective 51.7365
    stage 2: lever 2 on the chosen vocabulary
    ceiling O: vocabulary and tau chosen on the EVALUATION fold
      stage-1 pass 1: objective 51.7964
      stage-1 pass 2: objective 52.0234
      stage-1 pass 3: objective 52.0234
    V = background: other+unlabeled+clutter; building: building+house+rooftop+residential building; road: highway; water: water+lake; barren: barren+soil; forest: woodland+trees+woods; agricultural: farmland
    control R : V 49.58 on the held-out subsample; random same-size subsets mean 45.93, p95 49.71
    control R+: same arity change at random, mean 44.92, p95 49.78

exact evaluation pass (every cached pixel, each tile under its own fold):

## P1 -- five folds, exact on the held-out tiles

| fold | A | B | C | V | VC | O (ceiling) |
|---|---|---|---|---|---|---|
| 1 | 47.92 | 49.30 | 50.22 | 50.63 | 50.89 | 51.67 |
| 2 | 45.43 | 47.32 | 48.92 | 48.41 | 49.26 | 48.90 |
| 3 | 48.44 | 49.34 | 50.47 | 50.44 | 50.45 | 51.41 |
| 4 | 46.11 | 46.92 | 49.13 | 48.70 | 49.74 | 50.52 |
| 5 | 48.69 | 49.66 | 50.02 | 49.33 | 49.66 | 51.32 |

| comparison | mean | sd | folds + | mean−2sd | gate | catch-all-excluded mean |
|---|---|---|---|---|---|---|
| B − A  (lever 1) | +1.19 | 0.45 | 5/5 | +0.28 | ✅ | +1.39 |
| C − B  (lever 2) | +1.25 | 0.70 | 5/5 | -0.15 | ⛔ | +1.53 |
| ⭐ V − B  (vocabulary, with lever 1) | +1.00 | 0.79 | 4/5 | -0.58 | ⛔ | +1.53 |
| ⭐ VC − C  (vocabulary, on top of both levers) | +0.25 | 0.44 | 3/5 | -0.63 | ⛔ | +0.63 |
| VC − A  (everything) | +2.68 | 1.19 | 5/5 | +0.30 | ✅ | +3.55 |
| O − B  (peeking ceiling) | +2.26 | 0.81 | 5/5 | +0.63 | — | +2.74 |

### per class (pooled over the five held-out folds)

| class | A | B | C | V | VC | V − B | VC − C |
|---|---|---|---|---|---|---|---|
| background | 45.51 | 45.48 | 45.09 | 43.30 | 43.02 | -2.18 | -2.07 |
| building | 63.80 | 64.08 | 64.41 | 63.99 | 63.87 | -0.09 | -0.54 |
| road | 53.88 | 54.02 | 54.14 | 54.65 | 54.58 | +0.63 | +0.44 |
| water | 51.42 | 58.06 | 62.63 | 60.91 | 63.30 | +2.85 | +0.67 |
| barren | 35.77 | 36.67 | 37.44 | 37.45 | 37.97 | +0.78 | +0.53 |
| forest | 33.77 | 34.18 | 37.12 | 38.58 | 39.70 | +4.40 | +2.59 |
| agricultural | 47.50 | 47.28 | 47.71 | 47.68 | 47.69 | +0.40 | -0.02 |

### the chosen vocabulary, fold by fold

| class | published | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|---|
| background | background | other, unlabeled, clutter | other, unlabeled, clutter | clutter | other, clutter, pavement | other, unlabeled, clutter |
| building | building, house | house, rooftop, residential building | house, rooftop, residential building | house, rooftop, residential building | building, house, rooftop, residential building | building, house, rooftop, residential building |
| road | road | highway | highway | highway | road, street, highway | highway |
| water | water | water, lake | water, lake | water, lake, pond, canal | water, river, lake | water, lake |
| barren | barren, bareland, soil | barren, soil | barren, soil | barren, soil | barren, soil | barren, soil |
| forest | forest, tree | forest, woodland, trees | forest, woodland, trees | forest, woodland, trees, woods | forest, woodland, trees | woodland, trees, woods |
| agricultural | agricultural | farmland, agriculture | farmland, agriculture | farmland, agriculture | farmland, agriculture | farmland |

## Gates G4-G5

- G4 lever 1 B − A +1.19 ± 0.45 and lever 2 C − B +1.25 ± 0.70; recorded +1.16 ± 0.15 / +1.16 ± 0.19 (full resolution, 40k px/tile)
- G5 subsample vs exact B − A, max |Δ| over folds 0.027 (bar 0.15) ✅

## Predictions (prereg/predict_vocabulary_calibration.md)

- **V1** V − B clears the gate: **FAILS** (+1.00 ± 0.79; predicted +0.6, range +0.2 to +1.5)
- **V2** O − B < +3.0: **HOLDS** (+2.26)
- **V3** `barren` keeps `soil` in ≥ 4/5 folds: **HOLDS** (5/5)
- **V4** 0 < VC − C < V − B: **HOLDS** (VC − C +0.25, V − B +1.00)
- **V5** V beats control R p95 in ≥ 4/5 folds: **HOLDS** (4/5)
- **V5+** (amendment 1) V beats control R+ p95 in ≥ 4/5 folds: **HOLDS** (4/5) -- the arity check that decides what a V1 pass means

**CLOSURE (V1 and VC − C both fail): FIRES**
