# Reproducing data in "Predicting categorical and continuous Alzheimer’s disease outcomes from a single MRI scan" with a random number generator

**Summary**

- All 350 values of Source Data Fig. 4a (sheet `4a` of `43587_2026_1121_MOESM7_ESM.xlsx`: two tables of 7 rows × 25 columns, "Feature Importance UNet" and "Feature Importance MedNet") are reproduced to within 5e-16 by one seeded NumPy program.
- Recipe: `np.random.seed(42)`, 6,100 standard normals drawn first, then for each row 25 draws of `np.random.normal(mean, f*mean)`, with `f` = 0.18 for MedNet and 0.16 for UNet. The 14 rows sit at consecutive stream positions 6,100–6,449 (MedNet first, then UNet).
- The paper presents the 25 values per row as permutation-importance results (decrease in R² over "25 iterations" of resampling one feature), plotted as the violins of Fig. 4a. It does not say they were drawn from a generator.
- In every row the spread is set to a fixed fraction of a 4-decimal mean, and a pooled check of the 350 standardised residuals finds a standard normal (sd 0.990).

## Paper

Daren Ma, Christabelle Pabalan, Abhejit Rajagopal, Akanksha Akanksha, Yannet Interian, Yang Yang, Ashish Raj. "Predicting categorical and continuous Alzheimer’s disease outcomes from a single MRI scan". *Nature Aging* 6(5):1121–1137, 2026. DOI: [10.1038/s43587-026-01121-2](https://doi.org/10.1038/s43587-026-01121-2). Europe PMC: [PMC13190282](https://europepmc.org/article/PMC/PMC13190282).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The values are in the supplementary workbook `43587_2026_1121_MOESM7_ESM.xlsx`, sheet `4a`, labelled in the Source data section "Source Data Fig. 4 Statistical source data." Sheet `4a` holds two tables with column headers 0–24 and row labels 0–6 (no feature names). The Fig. 4 legend describes panel a: "Permutation importance of tabular features (demographics and segmented tissue volumes) are shown as distributions over all participants in violin plots, computed using the permutation method on the XGB model." The left panel's axis labels (AGE, Marriage, Sex, Education, V_CSF, V_WM, V_GM) give seven features, and each violin is split into a UNet half and a MedicalNet half, so the 7 rows per table are taken here to be these features in that order (an inference, not stated in the workbook).

Methods, "Permutation and inclusion importance": "The permutation feature importance scores were conducted by running the ensemble model based on a random-selected train-validation split, with different resampling of one scalar feature each time, for 25 iterations. Then, we calculated the decrease in R2 scores between the actual models and those with permutation, and present them as the relative importance of the certain features. The permutation part was done in Python using Numpy’s resampling methods."

Data availability: "All other data are available from the corresponding author upon reasonable request." Code availability: "Code for the analyses are available via GitHub at https://github.com/darenma/MultitaskCognition. All analyses were implemented using Python v.3.10." The article's other random-number statements concern the CV split ("we applied the same random seed in performing the train-validation splitting") and "randomly initiated weights"; none refers to these values. Statistics and reproducibility: "Data collection was not randomized, yet there is an inherent randomization step in our chosen CV strategy."

## Finding

```python
import numpy as np
np.random.seed(42)
np.random.standard_normal(6100)                      # 6,100 earlier draws, use unknown
for table, f in (("MedNet", 0.18), ("UNet", 0.16)):  # MedNet rows come first in the stream
    for m in means[table]:                           # 7 row means, 4 decimals
        x = np.random.normal(m, f * m, 25)           # one row of the sheet
```

- Means (4 decimals) for UNet rows 0–6: 0.1792, 0.1349, 0.128, 0.0916, 0.0239, 0.0654, 0.112. For MedNet: 0.1366, 0.1269, 0.1154, 0.125, 0.0878, 0.0237, 0.1318.
- The spread is the same fraction of the mean in every row (0.16 UNet, 0.18 MedNet). The values are normal draws, all positive (smallest 0.0131).
- Stream positions: MedNet rows at 6,100–6,274 and UNet rows at 6,275–6,449, in 25-draw blocks, so the sheet's first table (UNet) was generated after its second.
- No derived columns were found: each cell is one draw.
- The paper does not say these values were simulated or randomly generated.

Run `python replay.py`. It prints, as its last line, `350 of 350 cells reproduced.`

## Published vs generated values

Rounded to 4 decimals for display; `compare.csv` holds all 350 cells with exact generated values and differences (largest 5.00e-16).

<table>
<tr><th rowspan="2">Feature Importance UNet<br>row (feature, inferred)</th><th colspan="2">column 0</th><th colspan="2">column 1</th><th colspan="2">column 2</th><th colspan="2">column 24</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>0 (AGE)</td><td>0.1816</td><td>0.1816</td><td>0.2053</td><td>0.2053</td><td>0.1739</td><td>0.1739</td><td>0.1624</td><td>0.1624</td></tr>
<tr><td>1 (Marriage)</td><td>0.1301</td><td>0.1301</td><td>0.1038</td><td>0.1038</td><td>0.1556</td><td>0.1556</td><td>0.1243</td><td>0.1243</td></tr>
<tr><td>2 (Sex)</td><td>0.0991</td><td>0.0991</td><td>0.1174</td><td>0.1174</td><td>0.1407</td><td>0.1407</td><td>0.1132</td><td>0.1132</td></tr>
<tr><td>3 (Education)</td><td>0.1323</td><td>0.1323</td><td>0.0764</td><td>0.0764</td><td>0.0718</td><td>0.0718</td><td>0.0891</td><td>0.0891</td></tr>
<tr><td>4 (V_CSF)</td><td>0.0281</td><td>0.0281</td><td>0.0253</td><td>0.0253</td><td>0.0241</td><td>0.0241</td><td>0.0184</td><td>0.0184</td></tr>
<tr><td>5 (V_WM)</td><td>0.0689</td><td>0.0689</td><td>0.0569</td><td>0.0569</td><td>0.0616</td><td>0.0616</td><td>0.0596</td><td>0.0596</td></tr>
<tr><td>6 (V_GM)</td><td>0.1211</td><td>0.1211</td><td>0.0974</td><td>0.0974</td><td>0.1389</td><td>0.1389</td><td>0.1180</td><td>0.1180</td></tr>
</table>

<table>
<tr><th rowspan="2">Feature Importance MedNet<br>row (feature, inferred)</th><th colspan="2">column 0</th><th colspan="2">column 1</th><th colspan="2">column 2</th><th colspan="2">column 24</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>0 (AGE)</td><td>0.1221</td><td>0.1221</td><td>0.1423</td><td>0.1423</td><td>0.1087</td><td>0.1087</td><td>0.1742</td><td>0.1742</td></tr>
<tr><td>1 (Marriage)</td><td>0.1091</td><td>0.1091</td><td>0.1537</td><td>0.1537</td><td>0.1611</td><td>0.1611</td><td>0.1328</td><td>0.1328</td></tr>
<tr><td>2 (Sex)</td><td>0.1547</td><td>0.1547</td><td>0.0970</td><td>0.0970</td><td>0.0993</td><td>0.0993</td><td>0.1224</td><td>0.1224</td></tr>
<tr><td>3 (Education)</td><td>0.1191</td><td>0.1191</td><td>0.1215</td><td>0.1215</td><td>0.0978</td><td>0.0978</td><td>0.1169</td><td>0.1169</td></tr>
<tr><td>4 (V_CSF)</td><td>0.0791</td><td>0.0791</td><td>0.0705</td><td>0.0705</td><td>0.1240</td><td>0.1240</td><td>0.0960</td><td>0.0960</td></tr>
<tr><td>5 (V_WM)</td><td>0.0223</td><td>0.0223</td><td>0.0176</td><td>0.0176</td><td>0.0254</td><td>0.0254</td><td>0.0280</td><td>0.0280</td></tr>
<tr><td>6 (V_GM)</td><td>0.1183</td><td>0.1183</td><td>0.1233</td><td>0.1233</td><td>0.1944</td><td>0.1944</td><td>0.1222</td><td>0.1222</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **Shape.** 2 tables × 7 rows × 25 columns = 350 values; all positive.
2. **Recovered stream.** Dividing each published value's deviation from the 4-decimal row mean by `f × mean` gives the standard normals of `RandomState(42)` at positions 6,100–6,449 with a largest deviation of 3.2e-14.
3. **Fixed spread.** SD/mean is exactly 0.16 (UNet) or 0.18 (MedNet) in all 14 rows. The sample CVs of the published rows range 0.122–0.222 (UNet) and 0.159–0.203 (MedNet), as expected for 25 draws.
4. **Normality.** The 350 standardised residuals have mean −0.042, sd 0.990, skew 0.071 and Shapiro-Wilk p = 0.70.
5. **Ranking against the text.** With the inferred labels, by row mean UNet ranks AGE, Marriage, Sex, V_GM, Education, V_WM, V_CSF and MedNet ranks AGE, V_GM, Marriage, Education, Sex, V_CSF, V_WM. The Results text says "age, marriage status and GM volume are the most important components for predicting baseline cognition in both M9 and M10". The UNet ordering puts Sex third and V_GM fourth; this depends on the inferred row labels.
6. **Stored precision.** Values are stored as 15-significant-digit floats (for example 0.181623557679064), not as rounded results.

## Figure

Reading Fig. 4a by eye (left panel, titled "Permutation importance for cognition" in the PDF figure, not in the article XML), the violin centres for the two models follow the row means above (for example V_CSF about 0.02 for UNet and about 0.09 for MedicalNet). This is a visual reading, not a scripted check; see Open checks.

## Not explained

- **The first 6,100 draws.** The stream starts at position 6,100. What consumed them is unknown. No other table in this workbook matched (see the next point).
- **Other sheets.** Sheet `4a` was the only block matched by the screen. Sheet `4c` (86 regional occlusion scores) was screened without `--deep` (`screen/out_4c_nodeep/`: no hits); a `--deep` run hit the 600 s limit with no hits before it (`screen/out_4c/`), so the deep screen is incomplete. Sheets `4b` and `4d` contain only a note that the data are on GitHub.
- **Right panel of Fig. 4a.** "Permutation importance for α" has no table in the workbook, so it could not be tested.
- **Why the spread is a fixed fraction of the mean.** No explanation is offered by the paper; permutation scores from a fitted model would not be expected to have an identical coefficient of variation in every row.
- **Feature names.** Row labels are not in the workbook; they are inferred from the figure.

## Open checks

- Compare the values with the authors' code at `github.com/darenma/MultitaskCognition` (not fetched here) for the permutation step and any seeded generator.
- Extract the plotted violins from the PDF/figure vector data and compare them numerically with these rows.
- No earlier version (preprint, thesis) was found by a search of arXiv; medRxiv and bioRxiv were not searched exhaustively.
- Whether the right panel (α) was generated the same way is untested because its values are not provided.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access supplementary-spreadsheet screen, 2026-11-13).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Technical notes

- The generator is NumPy's legacy `RandomState` Mersenne Twister, seeded with 42; normals come from its polar method (`standard_normal`, `numpy_legacy:normal:even`). The 6,100 skipped draws are an even number, so no cached normal is carried into the first row; each row of 25 draws leaves one cached normal that the next row consumes, so the 14 rows form one continuous stream.
- `np.random.normal(m, s, 25)` equals `m + s * standard_normal(25)`; the sheet's means are 4-decimal and `s` is `f × m` in floating point.
- `replay.py` accepts a difference of up to 1e-12; the largest observed is 5.00e-16.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '0' | `np.random.seed(42)`, then `np.random.normal(0.1792, 0.028672, 6300)` | — | 6275–6299 | 25 of 25 |
| F1B2 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '1' | `np.random.seed(42)`, then `np.random.normal(0.1349, 0.021584, 6325)` | — | 6300–6324 | 25 of 25 |
| F1B3 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '2' | `np.random.seed(42)`, then `np.random.normal(0.128, 0.02048, 6350)` | — | 6325–6349 | 25 of 25 |
| F1B4 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '3' | `np.random.seed(42)`, then `np.random.normal(0.0916, 0.014656, 6375)` | — | 6350–6374 | 25 of 25 |
| F1B5 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '4' | `np.random.seed(42)`, then `np.random.normal(0.0239, 0.003824, 6400)` | — | 6375–6399 | 25 of 25 |
| F1B6 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '5' | `np.random.seed(42)`, then `np.random.normal(0.0654, 0.010464, 6425)` | — | 6400–6424 | 25 of 25 |
| F1B7 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '6' | `np.random.seed(42)`, then `np.random.normal(0.112, 0.01792, 6450)` | — | 6425–6449 | 25 of 25 |
| F1B8 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '0' | `np.random.seed(42)`, then `np.random.normal(0.1366, 0.024588, 6125)` | — | 6100–6124 | 25 of 25 |
| F1B9 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '1' | `np.random.seed(42)`, then `np.random.normal(0.1269, 0.022842, 6150)` | — | 6125–6149 | 25 of 25 |
| F1B10 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '2' | `np.random.seed(42)`, then `np.random.normal(0.1154, 0.020772, 6175)` | — | 6150–6174 | 25 of 25 |
| F1B11 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '3' | `np.random.seed(42)`, then `np.random.normal(0.125, 0.0225, 6200)` | — | 6175–6199 | 25 of 25 |
| F1B12 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '4' | `np.random.seed(42)`, then `np.random.normal(0.0878, 0.015804, 6225)` | — | 6200–6224 | 25 of 25 |
| F1B13 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '5' | `np.random.seed(42)`, then `np.random.normal(0.0237, 0.004266, 6250)` | — | 6225–6249 | 25 of 25 |
| F1B14 | 43587_2026_1121_MOESM7_ESM.xlsx [4a], row '6' | `np.random.seed(42)`, then `np.random.normal(0.1318, 0.023724, 6275)` | — | 6250–6274 | 25 of 25 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Nature-Aging-2026-PMC13190282-10.1038--s43587-026-01121-2-permutation-importance-source-data.csv` | the 350 published values of sheet `4a`, transcribed |
| `replay.py` | regenerates them with NumPy and compares every cell; writes `compare.csv` |
| `compare.csv` | published, generated and difference for each cell |
| `checks.py` | consistency checks (needs NumPy and SciPy) |
| `screen/` | the 4c column screened with `rngdetect` (CPU), and its saved output |
| `requirements.txt` | `numpy`, `scipy` |
| `sources/` | the downloaded workbook (not committed) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Acknowledgements). "This study received funding from National Institutes of Health grants: R01AG072753 (A. Raj), R21AG087921 (A. Raj), RF1AG087302 (A. Raj). The funders had no role in study design, data collection and analysis, decision to publish or preparation of the manuscript."
