# What are a few labelled tiles worth?

**Adapting SAM 3 to open-vocabulary remote-sensing segmentation: an equal-label study**

Priyanshu Kumar, Raj Gautam, Shounak Chakraborty, K. Sathya Babu · IIITDM Kurnool

[Paper (PDF)](paper_equal/main.pdf) · [Supplement (PDF)](paper_equal/supplement.pdf) · [Benchmark](benchmark/README.md)

SAM 3 can map an aerial image from class names alone ("building", "road", "water"). If you can also label a few image tiles, what is the best way to use them? We gave thirteen methods the **same labelled
tiles** (5, 25 or 200) and scored them on the **same test tiles**.

This is a comparison and a benchmark. We do not propose a new network, loss or training recipe.

## What we found

1. **Adapt the model.** An adapted SAM 3 has the best average score in 14 of 15 comparisons. With 25 and 200 tiles, the best adapted version is clearly ahead of every method that does not adapt SAM 3, in all ten comparisons. Which version is best depends on the dataset.
2. **Protect the classes you did not label.** Fine-tuning lowered the average score of unlabelled classes in 14 of 15 tests, clearly in 13. Letting the original model decide those classes repairs the loss
   without retraining.
3. **Label where you map.** On LoveDA, tiles from a single region gave SAM 3 no average gain in the other regions.

"Clearly" means that the 95% interval of the difference does not include zero.

### Results with 25 labelled tiles

| Dataset | SAM 3, no labels | Best without adapting SAM 3 | LoRA | Best adapted SAM 3 |
|---|---|---|---|---|
| LoveDA | 47.72 | 53.28 (small network) | 55.70 | **56.37** (fine-tune + network) |
| Potsdam | 66.04 | 76.60 (frozen SAM 3 + network) | **79.07** | **79.07** (LoRA) |
| Vaihingen | 71.52 | 77.91 (frozen SAM 3 + network) | **81.11** | **81.11** (LoRA) |
| UAVid | 57.15 | 66.61 (frozen SAM 3 + network) | 68.36 | **71.57** (deep fine-tune + network) |
| DLRSD | 38.01 | 43.55 (example image) | **52.97** | **52.97** (LoRA) |
| OpenEarthMap (later check) | 46.69 | 53.20 (frozen SAM 3 + network) | **56.36** | **56.36** (LoRA) |

Land-cover mIoU in percent, without the background class; mean of three random sets of labelled tiles. Bold is the best average in the row, which is not always a clear lead over the other adapted models. All
methods and budgets: [`benchmark/BASELINES.md`](benchmark/BASELINES.md). Intervals: the supplement.

## Which method should I use?

| You have | Our advice |
|---|---|
| About 5 tiles | Use the fine-tune or LoRA only if the tiles show every class well. Otherwise label more, or leave SAM 3 alone. Do not tune thresholds. |
| About 25 tiles | Train LoRA in every block, on all the tiles. |
| About 200 tiles | Try both: LoRA, and the fine-tune combined with a small network. |
| Classes you could not label | Keep the original model and let it decide those classes. |

With a weaker base model (CLIP), a small network alone is often better than the adapted model alone. All our runs fit on one 16 GB graphics card.

## Try the benchmark

You need only Python and NumPy: no graphics card and no dataset.

```bash
git clone https://github.com/FasterThanAi/FreeTraining-OVSS.git
cd FreeTraining-OVSS/benchmark

python evaluate.py check                                     # recompute every recorded value
python evaluate.py compare --dataset loveda --a LR --b FT    # LoRA against the fine-tune, with its interval
python evaluate.py unlabelled                                # what adaptation costs the unlabelled classes
```

To score your own method on the same tiles, follow [`benchmark/README.md`](benchmark/README.md). The datasets, their labels and the trained model weights are **not** included. Please get the datasets from
their owners.

## Where things are

| Folder | Contents |
|---|---|
| [`paper_equal/`](paper_equal) | the current paper and supplement, with their source |
| [`benchmark/`](benchmark) | tile lists, per-tile results and the scorer |
| [`prereg/`](prereg) | predictions written before the runs, including the ones that failed |
| [`results/`](results) | score tables and records behind the paper's numbers |
| [`scripts/`](scripts) | training, scoring and figure code |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | why each design choice was made |

The other `paper*` folders and the `*_RESULTS.md` files come from earlier stages of the project. They are kept as a record, and some of their conclusions have been replaced by the paper above.

## Limits to know about

- SAM 3 was studied in full. On CLIP we repeated only the main methods.
- Five tiles are a risk. On seven further random sets, the fine-tune and LoRA gained on Potsdam, Vaihingen and UAVid in every set, and lost about five points on average on LoveDA and DLRSD ([scorecard](results/five_draws/SCORECARD.md)). The main tables use the first three sets. On DLRSD, letting the original model decide the classes that the five tiles miss recovers most of the loss but leaves no gain ([scorecard](results/five_defer/SCORECARD.md)).
- The results with 25 and 200 tiles for the adapted models rest on three random sets.
- "Equal labels" means equal *training* labels. The learning rates for CLIP were chosen with 30 extra labelled tiles per dataset.
- We counted labelled tiles, not hours of labelling work.

## Credits and licence

This work builds on [SAM 3](https://github.com/facebookresearch/sam3), SegEarth-OV and SegEarth-OV3, and compares several published methods; the paper cites them all. Their code and weights have their own licences.
We have not chosen a licence for this repository yet.

*Last updated 1 January 2027. The [earlier front page](docs/README_SEP2026.md) is kept for history.*
