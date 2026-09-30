# Vocabulary calibration -- /home/priyanshu/FreeTraining-OVSS/configs/vocab_pool_loveda.json

1669 tiles, 36 words, stride 4, published tau 0.5, subsample 10000 px/tile, seed 0

## Gates (published tau, every tile)

| vocabulary | full resolution (cache run) | stride cache | recorded eval.py |
|---|---|---|---|
| published | 47.37 | 47.38 | 47.38 ✅ |
| k1 | 40.88 | 40.89 | 40.90 ✅ |
| k3 | 45.11 | 45.12 | 45.13 ✅ |

## P2 -- deployment: 200 calibration tiles from results/explainer/loveda.json, 1469 held out

    lever 2 on the published vocabulary
    stage 1: vocabulary + tau
      stage-1 pass 1: objective 51.8965
      stage-1 pass 2: objective 51.9466
      stage-1 pass 3: objective 51.9466
    stage 2: lever 2 on the chosen vocabulary

| rung | predicted mIoU | catch-all-excluded |
|---|---|---|
| A | 47.65 | 47.94 |
| B | 47.67 | 48.78 |
| C | 49.05 | 50.11 |
| V | 49.07 | 50.30 |
| VC | 49.09 | 50.35 |

V − B +1.40 · VC − C +0.04 · VC − A +1.43

chosen vocabulary:
  background     other, clutter, pavement   (published: background)
  building       rooftop, residential building   (published: building, house)
  road           road, street, highway   (published: road)
  water          water, lake, canal   (published: water)
  barren         barren, soil   (published: barren, bareland, soil)
  forest         forest, trees   (published: forest, tree)
  agricultural   farmland   (published: agricultural)

wrote cls_loveda_vocabcal.txt, four configs and /home/priyanshu/splits/loveda_vocabcal_heldout.txt. From ~/SegEarth-OV-3:
    python eval.py ./configs/cfg_loveda.py --cfg-options test_dataloader.dataset.ann_file=/home/priyanshu/splits/loveda_vocabcal_heldout.txt
    python eval.py ./configs/cfg_loveda_vocabcal_B.py
    python eval.py ./configs/cfg_loveda_vocabcal_C.py
    python eval.py ./configs/cfg_loveda_vocabcal_V.py
    python eval.py ./configs/cfg_loveda_vocabcal_VC.py
