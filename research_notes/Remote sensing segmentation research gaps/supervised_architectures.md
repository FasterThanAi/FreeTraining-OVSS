# Evaluation and methodology practices in supervised remote-sensing semantic segmentation architectures (2022 anchor, 2023-2026)

**Reading status (honest scope).**
- **Full text read:**
  - UNetFormer (ISPRS J. 2022, arXiv 2109.08937). The PDF was extracted to text and the dataset, implementation and results sections were read.
  - GeoSeg code (the UNetFormer authors' public repo): README, `config/vaihingen/unetformer.py`, `geoseg/datasets/vaihingen_dataset.py`, `train_supervision.py`.
  - RS3Mamba (arXiv 2404.02457, HTML).
  - CM-UNet (arXiv 2405.10530, HTML).
  - AerialFormer (arXiv 2306.06842, HTML; first 100k chars).
  - LOGCAN++ (arXiv 2406.16502, HTML; first 100k chars).
  - Samba (arXiv 2404.01705; PDF extracted, dataset, setup and conclusion sections read).
  - PyramidMamba (arXiv 2406.10828; PDF extracted, dataset and setup sections read).
  - RS-Mamba / RSM-SS (arXiv 2404.02668, HTML).
- **Abstract or search snippet only:**
  - Kattenborn et al. 2022 (ISPRS Open J.), abstract only.
  - RSSFormer (IEEE TIP 2023), abstract via search only.
  - SFA-Net (Remote Sensing 2024), search snippet only; the MDPI page returned 403.
- **Not read (fetch failed or out of budget):**
  - DocNet CVPR 2024 (CVF PDF returned 403);
  - Samba / PyramidMamba results tables (not extracted);
  - LightFormer 2025 (arXiv HTML 404);
  - RSSFormer and SFA-Net full texts.
- **Caveats.**
  - Most papers above are arXiv versions; the published journal versions may differ.
  - Several items (RS3Mamba, CM-UNet, LOGCAN++, Samba, PyramidMamba) have no confirmed venue in what I read. CM-UNet, RS3Mamba and LOGCAN++ are commonly listed as IEEE GRSL / TGRS / ICASSP items, but I did not verify this; the report writer should not state venues for them from these notes.
- **Extraction caveat.** Numbers below that come via the WebFetch summariser were checked against its quoted sentences where possible. Margins marked "computed" were computed by the summariser from the extracted tables, not stated by the authors.

---

## 1. Which split is used for model selection vs reporting? Is the validation set the test set? Is the best checkpoint picked on the test set?

### Takeaway
In the dominant code base for ISPRS Vaihingen/Potsdam (GeoSeg, used by UNetFormer and its many derivatives), the "validation" loader reads the test folder, and the single saved best checkpoint is selected by the F1 score on that set. So checkpoint selection is done on the test set by default. Samba states openly that its Vaihingen and Potsdam test tiles are also its validation tiles. Most other papers read (RS3Mamba, CM-UNet, LOGCAN++, AerialFormer, PyramidMamba) define no validation split for Vaihingen/Potsdam and do not state a checkpoint rule. LoveDA and OpenEarthMap are often reported on the public validation set instead of the hidden test server.

### Cited Findings
- **GeoSeg Vaihingen config:** the validation dataset is constructed with no path argument (`val_dataset = VaihingenDataset(transform=val_aug)`). The checkpoint is chosen with `monitor = 'val_F1'`, `monitor_mode = 'max'`, `save_top_k = 1`, validation every epoch. — [GeoSeg config/vaihingen/unetformer.py](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/config/vaihingen/unetformer.py)
- **The default data root of `VaihingenDataset` is the test folder:** `def __init__(self, data_root='data/vaihingen/test', mode='val', ...`. So the "val" set that selects the checkpoint is the test set. — [GeoSeg vaihingen_dataset.py](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/geoseg/datasets/vaihingen_dataset.py)
- **GeoSeg README:**
  - The Vaihingen and Potsdam test sets are built from `test_images` + `test_masks_eroded` with split mode "val".
  - For validation it says only "you can select some images from the training set to build it" (optional, not the default).
  - UAVid and LoveDA have separate train/val folders, and their test sets go to the official CodaLab servers. — [GeoSeg README](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/README.md)
- **The checkpoint callback in `train_supervision.py`** is `ModelCheckpoint(save_top_k=config.save_top_k, monitor=config.monitor, ...)`, i.e. it is driven by the config above. — [GeoSeg train_supervision.py](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/train_supervision.py)
- **The UNetFormer paper** gives Vaihingen as 17 test IDs (2, 4, 6, ..., 38) and "the remaining 16 images for training", and Potsdam as 14 test IDs and 23 train images. No validation split is described for either. UAVid uses its 70-image validation set, and LoveDA reports to the official test set. — [UNetFormer arXiv 2109.08937](https://arxiv.org/abs/2109.08937) (full text read)
- **Samba, Vaihingen:** "We use tiles 2, 4, 6, ... 38 for testing (the same set of images for validation too)". Potsdam: "For testing and validation, we use images with ID 2_13, ... 7_13". LoveDA: "the validation set used for performance evaluation". — [Samba arXiv 2404.01705](https://arxiv.org/abs/2404.01705)
- **PyramidMamba:**
  - OpenEarthMap: "we use the validation set for quantitative comparisons since the test set is not open public".
  - Training also used "An early stopping strategy ... to prevent over-fitting", yet no Vaihingen/Potsdam validation split is described (the Potsdam split "followed the official partition for training and testing"). So the set the early stopping monitored is unstated. — [PyramidMamba arXiv 2406.10828](https://arxiv.org/abs/2406.10828)
- **RS3Mamba:**
  - "The total epochs were set to 50, with one test per epoch."
  - No validation split is mentioned for Vaihingen or LoveDA Urban, and the paper does not say which epoch is reported. — [RS3Mamba arXiv 2404.02457](https://arxiv.org/html/2404.02457)
- **CM-UNet:** train/test splits only (Potsdam 23/14, Vaihingen 12/4, LoveDA 1156/677). No validation split and no model-selection rule. — [CM-UNet arXiv 2405.10530](https://arxiv.org/html/2405.10530)
- **LOGCAN++:** no validation split for Vaihingen/Potsdam and no checkpoint rule. For LoveDA it cites the standard 2522/1669/1796 division. — [LOGCAN++ arXiv 2406.16502](https://arxiv.org/html/2406.16502)
- **AerialFormer:**
  - Potsdam "is split into 24 images for training and 14 images for validation/testing"; a later passage calls the 14 images test. Internal inconsistency.
  - iSAID is benchmarked on its val set.
  - LoveDA is submitted to the official server, with train+val merged.
  - No checkpoint rule is stated. — [AerialFormer arXiv 2306.06842](https://arxiv.org/html/2306.06842)
- **Counter-example (good practice):** RS-Mamba (RSM-SS, on WHU building and Massachusetts roads, not the ISPRS sets) states "Checkpoints capturing the highest F1-scores on the validation sets were preserved for subsequent testing", with separate val and test splits. — [RS-Mamba arXiv 2404.02668](https://arxiv.org/html/2404.02668)

### Inferences
- Any paper that trains with the GeoSeg configs unchanged on Vaihingen/Potsdam reports a test-selected (best-epoch-on-test) number. UNetFormer, and very likely the GeoSeg-derived Mamba papers by the same or related groups, are in this category. This is an inference from the code defaults; the papers do not say so. Samba is the only paper read that says it outright.
- "One test per epoch" (RS3Mamba) without an epoch rule is consistent with best-epoch-on-test reporting, but it is not proof of it.
- On LoveDA and OpenEarthMap, "val as test" is common (Samba, PyramidMamba). These numbers are not comparable with test-server numbers (UNetFormer, AerialFormer), yet they appear in the same comparison tables. See §3.

### Gaps
- I could not verify whether RS3Mamba, CM-UNet, LOGCAN++ or PyramidMamba actually used GeoSeg's default val=test loader. Their code configs were not read.
- DocNet, RSSFormer and SFA-Net model-selection practice is unknown (not read).
- I found no published meta-study that counts how many RS segmentation papers select checkpoints on the test set.

---

## 2. Single runs? Seeds, variance, confidence intervals, significance? How large are the improvements?

### Takeaway
Every paper read reports single numbers, with no seeds, standard deviations, repeated runs, intervals or significance tests. Claimed margins over the best competitor are typically 0.4–1.8 mIoU on Vaihingen, Potsdam and LoveDA. Several papers' text misstates the margin relative to its own tables.

### Cited Findings
- **RS3Mamba:**
  - "All tables report single values with no standard deviations or multiple seeds" (summariser).
  - Vaihingen mIoU 82.78 vs UNetFormer 81.97 (+0.81) and vs the best competitor CMTFNet 82.12 (+0.66, computed). mF1 +0.49.
  - LoveDA Urban mIoU 50.93 vs 49.12 (+1.81).
  - The text claims building IoU "+0.44%", but Table I gives 93.83 vs 92.78 (+1.05).
  - Its own complexity table lists RS3Mamba mIoU 82.62 vs 82.78 in Table I. — [RS3Mamba](https://arxiv.org/html/2404.02457)
- **CM-UNet:**
  - No seeds or std.
  - Potsdam: it "surpasses UNetformer by margins of 0.25%, 0.56%, and 0.41%" (mF1, OA, mIoU).
  - Vaihingen: the text claims "surpassing competitors by 2.78% to 16.08%", but against the best tabled competitor (FTUNetformer, 84.10) the margin is 1.38 (computed); 2.78 is only against UNetFormer.
  - LoveDA +1.44 over UNetFormer (computed). — [CM-UNet](https://arxiv.org/html/2405.10530)
- **LOGCAN++:**
  - No seeds or std.
  - Vaihingen mIoU 74.72 vs FarSeg 73.67 (+1.05); Potsdam 78.58 vs FarSeg 77.98 (+0.60); LoveDA 53.35 vs DDP 52.54 (+0.81) (computed).
  - The text's per-competitor margins for DDP and UNetFormer on Vaihingen are swapped relative to the table. — [LOGCAN++](https://arxiv.org/html/2406.16502)
- **AerialFormer:**
  - No seeds or std.
  - iSAID +0.3 / +1.2 / +2.1 mIoU over RingMo (T/S/B); LoveDA +1.7 (54.1 vs 52.4); Potsdam with clutter +1.7 over SegFormer.
  - The text's iSAID small-vehicle margins (1.4/2.4/2.5) do not match its Table I (about 3.1/2.6/3.9). — [AerialFormer](https://arxiv.org/html/2306.06842)
- **RS-Mamba:** single run. WHU +0.63 IoU, Massachusetts roads +1.08 IoU over the best competitor (computed). — [RS-Mamba](https://arxiv.org/html/2404.02668)
- **UNetFormer:**
  - Single numbers throughout.
  - The Vaihingen text claims it outperforms other lightweight networks "by a significant margin", with no significance test. In the Transformer-encoder comparison it "outperforms other networks by at least 0.3% in F1 score". — [UNetFormer](https://arxiv.org/abs/2109.08937) (full text read)

### Inferences
- Margins of 0.4–1.0 mIoU are within the run-to-run variation one would expect from GPU non-determinism and checkpoint choice. No paper read measures that variation, so none of these SOTA claims is statistically supported.
- Repeated text-vs-table mismatches (RS3Mamba, CM-UNet, LOGCAN++, AerialFormer, plus RS3Mamba's two different mIoUs for itself) suggest weak internal review of the numbers.

### Gaps
- I did not find a published RS-segmentation study that measures seed variance on Vaihingen/Potsdam/LoveDA for these architectures. Such a study might exist; I did not search exhaustively.
- PyramidMamba and Samba margins were not extracted (their results tables were not parsed).

---

## 3. Baselines copied from other papers with different protocols (crop, TTA, clutter, eroded boundaries, splits)?

### Takeaway
No paper read states whether its baseline numbers were retrained or copied. Meanwhile the protocols demonstrably differ across papers whose numbers share comparison tables:
- the Vaihingen test set is 17 tiles, 14 tiles, or 4 tiles;
- TTA is on or off;
- clutter is included or excluded;
- labels are eroded or full;
- LoveDA is scored on val or on the test server.

### Cited Findings
- **Vaihingen test sets differ:**
  - UNetFormer: 17 test IDs, 16 train. — [UNetFormer](https://arxiv.org/abs/2109.08937)
  - Samba: the same 17 IDs. — [Samba](https://arxiv.org/abs/2404.01705)
  - LOGCAN++: 16 training IDs (1, 3, 5, ..., 37) and "the other 14 tiles for testing". The summariser notes 16 + 14 ≠ 33. — [LOGCAN++](https://arxiv.org/html/2406.16502)
  - RS3Mamba and CM-UNet: "12 patches for training and 4 patches for testing". — [RS3Mamba](https://arxiv.org/html/2404.02457), [CM-UNet](https://arxiv.org/html/2405.10530)
- **CM-UNet (4 Vaihingen test tiles) tabulates UNetFormer at 82.70 and RS3Mamba at 83.30.** It does not say whether these were rerun on its split. — [CM-UNet](https://arxiv.org/html/2405.10530)
- **TTA differs:**
  - UNetFormer: "During the test phase, multi-scale and random flip augmentations were used" (Vaihingen/Potsdam/LoveDA). GeoSeg README examples use `-t 'd4'` (multi-scale) for Vaihingen/LoveDA and `-t 'lr'` (flip) for Potsdam/UAVid. — [UNetFormer](https://arxiv.org/abs/2109.08937), [GeoSeg README](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/README.md)
  - CM-UNet uses flip TTA, and LOGCAN++ uses multi-scale 0.5–1.5 plus flip. — [CM-UNet](https://arxiv.org/html/2405.10530), [LOGCAN++](https://arxiv.org/html/2406.16502)
  - PyramidMamba uses flips plus multi-scale TTA. — [PyramidMamba](https://arxiv.org/abs/2406.10828)
  - AerialFormer does not mention TTA; RS3Mamba does not state it. — [AerialFormer](https://arxiv.org/html/2306.06842), [RS3Mamba](https://arxiv.org/html/2404.02457)
  - TTA is switched off for ablations (UNetFormer: "For a fair comparison, the test time augmentation strategies and auxiliary loss were not used in all ablation studies"; PyramidMamba likewise). The authors therefore treat TTA as a confound, yet the main SOTA tables mix TTA and non-TTA entries without saying so. — [UNetFormer](https://arxiv.org/abs/2109.08937), [PyramidMamba](https://arxiv.org/abs/2406.10828)
- **Eroded boundaries:** GeoSeg builds the Vaihingen and Potsdam test sets from `test_masks_eroded`. Neither the UNetFormer paper nor the other papers read state whether eroded or full labels were used. — [GeoSeg README](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/README.md)
- **Clutter:**
  - GeoSeg computes Vaihingen/Potsdam mIoU and F1 as `np.nanmean(...[:-1])`, excluding the last class (clutter), while OA is computed over all classes. — [GeoSeg train_supervision.py](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/train_supervision.py)
  - Samba: "The clutter class is not calculated in evaluation." — [Samba](https://arxiv.org/abs/2404.01705)
  - LOGCAN++ scores clutter/background as a class. — [LOGCAN++](https://arxiv.org/html/2406.16502)
  - AerialFormer reports Potsdam both with clutter (Table II) and without ("we ignored the clutter category", Table III). — [AerialFormer](https://arxiv.org/html/2306.06842)
  - RS3Mamba tables show five foreground classes, and the paper does not say how clutter enters the mean. — [RS3Mamba](https://arxiv.org/html/2404.02457)
- **Bands:**
  - UNetFormer and AerialFormer use Potsdam RGB only, from the TOP tiles. — [UNetFormer](https://arxiv.org/abs/2109.08937), [AerialFormer](https://arxiv.org/html/2306.06842)
  - Vaihingen is IRRG by construction (UNetFormer, Samba). — [Samba](https://arxiv.org/abs/2404.01705)
  - GeoSeg's Potsdam preparation passes `--rgb-image`. — [GeoSeg README](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/README.md)
  - Potsdam excluded tile: UNetFormer and CM-UNet drop 7_10 ("error annotations"). AerialFormer uses 24 training tiles (so presumably keeps it). — [UNetFormer](https://arxiv.org/abs/2109.08937), [CM-UNet](https://arxiv.org/html/2405.10530), [AerialFormer](https://arxiv.org/html/2306.06842)
- **LoveDA protocol differs:**
  - Test server: UNetFormer; AerialFormer (train+val merged).
  - Validation set: Samba, "with the validation set used for performance evaluation".
  - Urban-only subset with 1156/677: RS3Mamba and CM-UNet, whose "test" of 677 images is the size of the Urban validation split. — [UNetFormer](https://arxiv.org/abs/2109.08937), [AerialFormer](https://arxiv.org/html/2306.06842), [Samba](https://arxiv.org/abs/2404.01705), [RS3Mamba](https://arxiv.org/html/2404.02457), [CM-UNet](https://arxiv.org/html/2405.10530)
- **Silence on provenance.**
  - RS-Mamba says "The benchmark methods tested on the same dataset are based on the same splitting of the dataset and use the same data", without saying whether they were rerun. — [RS-Mamba](https://arxiv.org/html/2404.02668)
  - LOGCAN++ says the setup was "standardized". — [LOGCAN++](https://arxiv.org/html/2406.16502)
  - AerialFormer gives no source for its baselines. — [AerialFormer](https://arxiv.org/html/2306.06842)

### Inferences
- "Vaihingen mIoU" in this literature names at least three different test sets (17, 14 and 4 tiles), two label variants (eroded or full) and two class sets (with or without clutter). With TTA on or off, a single "SOTA" table can combine up to 2×3×2×2 protocol variants.
- When a paper compares against a number it did not rerun, a 0.5–1.5 mIoU margin is smaller than plausible protocol effects; TTA alone typically adds about 1 point. That TTA figure is my expectation, not measured in these papers.
- The LoveDA "677 test" used by RS3Mamba and CM-UNet matches the Urban validation count. If so, it is a val-as-test protocol, labelled "test". This is inferred from split sizes; the papers do not say so.

### Gaps
- Whether specific baseline rows (e.g. CM-UNet's UNetFormer 82.70) were copied or rerun cannot be determined from the papers.
- I did not quantify the TTA or eroded-label effect from any source.

---

## 4. Metric definitions and dataset-version inconsistencies

### Takeaway
Papers mix OA, mean F1 and mIoU, with or without clutter, and computed over eroded or full labels. The code base excludes clutter from mIoU/F1 but not from OA, and the papers rarely state this.

### Cited Findings
- **UNetFormer** defines its accuracy metrics as "overall accuracy (OA), mean F1 score (F1) and mean intersection over union (mIoU)". The paper does not state clutter exclusion. — [UNetFormer](https://arxiv.org/abs/2109.08937)
- **GeoSeg code:**
  - mIoU and F1 drop the last class for `vaihingen`, `potsdam`, `whubuilding`, `massbuilding`, `cropland`, while "OA is computed without any slicing".
  - For other datasets nothing is dropped.
  - So the reported OA and mIoU in the same row are computed over different class sets. — [GeoSeg train_supervision.py](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/train_supervision.py)
- **AerialFormer** shows that the choice matters, with two Potsdam tables (with and without clutter). It notes clutter is the hardest class, with the lowest F1. — [AerialFormer](https://arxiv.org/html/2306.06842)
- **RS3Mamba and CM-UNet** report Vaihingen with mF1, OA and mIoU and give no definition of the class set. — [RS3Mamba](https://arxiv.org/html/2404.02457), [CM-UNet](https://arxiv.org/html/2405.10530)
- **The total tile count for Vaihingen is reported inconsistently:** UNetFormer and PyramidMamba say 33 tiles; RS3Mamba and CM-UNet use 16 (12 + 4); LOGCAN++ uses 30 (16 + 14). — sources as above.

### Inferences
- The clutter exclusion is mainly visible in code, not in papers. A reader comparing a paper that includes clutter (LOGCAN++) with one that excludes it (GeoSeg-based) is comparing different metrics.

### Gaps
- iSAID and OpenEarthMap metric conventions were not checked in detail.
- I found no paper in this set that discusses Potsdam RGB vs IRRG as a confound.

---

## 5. Spatial autocorrelation, train/test leakage from tiling, and cross-region generalisation

### Takeaway
The main RS segmentation benchmarks are evaluated with in-distribution splits.
- **Vaihingen and Potsdam:** tiles of one city, with test tiles interleaved with training tiles.
- **OpenEarthMap:** in PyramidMamba's description, each region's images are "randomly divided" into train/val/test.
- **LoveDA val** is commonly treated as a test set.

None of the papers read tests cross-city or cross-region transfer. Kattenborn et al. (2022) show that random hold-outs can inflate CNN accuracy by up to 28% relative to spatial block validation.

### Cited Findings
- **Kattenborn et al. 2022** (abstract only): "a validation with randomly sampled holdouts overestimated the model performance by up to 28%". They recommend that models "should be tested with spatial cross-validation strategies" and across "multiple independent remote sensing acquisitions"; otherwise "the estimated performance of any geospatial deep learning method is likely to be overestimated". — [Kattenborn et al. 2022, ISPRS Open J. (abstract page)](https://rsc4earth.de/publication/kattenborn-spatially-2022/); [DOAJ record](https://doaj.org/article/23b9fa0bb95147349b20e4cdb872469e)
- **OpenEarthMap as used by PyramidMamba:** "the remote sensing images of each region were randomly divided into training, validation, and test sets". The validation set is used for comparison. Every region therefore appears in both training and evaluation. — [PyramidMamba](https://arxiv.org/abs/2406.10828)
- **Vaihingen/Potsdam:**
  - Test tiles are drawn from the same flight as training tiles. In UNetFormer and Samba they are alternating IDs (2, 4, 6, ... test vs the rest train).
  - Training patches are cut with overlap (GeoSeg train split stride 512 on 1024 patches); test patches are non-overlapping. — [UNetFormer](https://arxiv.org/abs/2109.08937), [GeoSeg README](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/README.md)
- **No cross-domain test in the supervised papers read.**
  - Samba and RS3Mamba (LoveDA) evaluate on Urban only or on the val split. None trains on one city and tests on another.
  - The only generalisation-related limitation found: RS-Mamba says its models "require extensive training data, thus limiting RSM's applicability in tasks lacking labeled data". — [RS-Mamba](https://arxiv.org/html/2404.02668)
- **In-project evidence (this repo, not external):** the project's own revision check found that 36% of LoveDA evaluation tiles touch a labelled tile, and that labels from one LoveDA region do not transfer (fused − tuned −1.80 at 25 tiles). — `CLAUDE.md` §6 (project record, not a publication)

### Inferences
- Because test tiles in Vaihingen/Potsdam are adjacent to training tiles in the same orthomosaic, reported accuracy is an interpolation score. Kattenborn's result suggests it could be optimistic for transfer use. The size of that optimism for these specific benchmarks is unmeasured in the papers read.
- Cross-region generalisation is a near-universal gap in the architecture papers read.

### Gaps
- Kattenborn et al. was read at abstract level only. The 28% figure is from a drone tree-species task, not ISPRS/LoveDA.
- I did not find a study that measures the random-vs-spatial split gap on Vaihingen, Potsdam or LoveDA specifically.
- Domain-adaptation benchmarks (e.g. LoveDA Urban→Rural) exist, but supervised architecture papers do not report them. I did not verify any specific paper doing so.

---

## 6. Cost reporting (FLOPs, params, speed) consistency

### Takeaway
Cost is reported at different input sizes (256², 512², 1024²), on different GPUs, with or without speed. Some papers' text contradicts their own cost tables.

### Cited Findings
- **UNetFormer:**
  - Speed is reported at 1024×1024 (UAVid, LoveDA, Vaihingen tables) and 512×512 (one table) on a "single NVIDIA GTX 3090 GPU".
  - It claims up to 322.4 FPS at 512×512 and 115.6 FPS on the UAVid comparison. — [UNetFormer](https://arxiv.org/abs/2109.08937)
- **RS3Mamba:**
  - Complexity is measured with "two 256×256 images" on an RTX 4090.
  - It reports FLOPs, params and memory (31.65 G, 43.32 M, 2332 MB), no speed.
  - It admits "additional model complexity compared to the baseline UNetformer". — [RS3Mamba](https://arxiv.org/html/2404.02457)
- **CM-UNet:**
  - Complexity is "measured by two 256×256 images on a single NVIDIA 3090 GPU", with no speed.
  - The text claims "lower FLOPs and parameter counts" than UNetFormer, but its Table V shows CM-UNet 6.01 G / 12.89 M / 366 MB vs UNetFormer 5.87 G / 11.69 M / 314 MB. — [CM-UNet](https://arxiv.org/html/2405.10530)
- **LOGCAN++:** FLOPs at 512×512×3 (51.26 G, 31.05 M params). No inference speed. — [LOGCAN++](https://arxiv.org/html/2406.16502)
- **AerialFormer:**
  - Speed is averaged over 10,000 runs at 512×512, batch 1, with no timing hardware named. Training used RTX 8000.
  - The text gives TransUNet 0.038 s while the table says 0.023 s. — [AerialFormer](https://arxiv.org/html/2306.06842)
- **RS-Mamba:** FLOPs only in the change-detection scaling study, not for segmentation. — [RS-Mamba](https://arxiv.org/html/2404.02668)
- **Cost is rarely reported with TTA**, even though the reported accuracy uses TTA (UNetFormer, CM-UNet, LOGCAN++, PyramidMamba use multi-scale and/or flip TTA). Inferred: no cost table read includes TTA passes.

### Inferences
- FLOPs at 256² (Mamba papers) vs 512² or 1024² (others) are not comparable. FLOPs scale roughly with pixel count, so 256² figures look 4–16× smaller.
- Accuracy is measured with TTA (multiple forward passes), while cost is measured on one pass. So the accuracy–efficiency trade-off claimed is not the one deployed.

### Gaps
- I did not check whether any paper reports latency on the full tile with sliding windows.

---

## 7. What do the papers themselves list as limitations?

### Takeaway
Most architecture papers have no limitations section.
- Where limitations appear, they concern the architecture: Mamba's weak local detail, complexity, insufficient pre-training.
- No paper read lists evaluation-protocol limitations: single runs, test-set selection, spatial leakage, copied baselines.

### Cited Findings
- **UNetFormer:** no limitations section. The conclusion only promises future work on Transformers for geospatial tasks. — [UNetFormer](https://arxiv.org/abs/2109.08937)
- **RS3Mamba:** no dedicated section. It says "the existing VSS-based backbones are still in the development stage, and due to its insufficient pre-training, it is hard to outperform the classic ResNet", and notes the added complexity. — [RS3Mamba](https://arxiv.org/html/2404.02457)
- **CM-UNet:** "None" (no limitations discussed). — [CM-UNet](https://arxiv.org/html/2405.10530)
- **LOGCAN++:** no limitations section; future work mentions SAM. — [LOGCAN++](https://arxiv.org/html/2406.16502)
- **AerialFormer:** no dedicated section. It notes that correct predictions of unlabelled cars are "penalized as false positive", that the size–performance trade-off "doesn't seem favorable" on Potsdam, and that clutter is the hardest class. — [AerialFormer](https://arxiv.org/html/2306.06842)
- **Samba:**
  - Errors: "omission of certain small objects ... false negative errors".
  - Future work: "the ability of Mamba-based methods to extract local information is limited"; transfer learning is important given "limited access to annotated remote sensing image data". — [Samba](https://arxiv.org/abs/2404.01705)
- **RS-Mamba:** "overly simplistic, not fully leveraging the potential of SSMs"; "require extensive training data". — [RS-Mamba](https://arxiv.org/html/2404.02668)

### Inferences
- AerialFormer's unlabelled-car remark is the only acknowledgement found that label quality limits the benchmark ceiling. This bears on "benchmark saturation": gains of under 1 mIoU at 85–88% mIoU (Vaihingen/Potsdam) may be at the label-noise floor. This is an inference; it is not measured in these papers.

### Gaps
- Not read: DocNet (CVPR 2024), RSSFormer (TIP 2023), SFA-Net (Remote Sensing 2024), LightFormer (2025), and other 2025–2026 TGRS/ISPRS works.
  - RSSFormer: abstract only, from search. It evaluates on LoveDA, Vaihingen, Potsdam and iSAID. — [OpenAlex record](https://api.openalex.org/works/doi:10.1109%2FTIP.2023.3238648)
  - SFA-Net: search snippet only. It evaluates on UAVid, Potsdam, Vaihingen and LoveDA. — [MDPI](https://mdpi.com/2072-4292/16/17/3278)
  - Their protocol details are unknown. The total is 9 papers read in full or in large part, below the 12–20 target.
- I found no meta-analysis specifically on RS segmentation benchmark saturation in the time available.
