# Does FAST preserve the direction of calcium activity in the fly brain?

**IPT 553000 · Final project · Code implementation on a different dataset**

I applied [Wang et al.’s FAST model](https://doi.org/10.1038/s41467-025-64681-8) to two Drosophila light-sheet movies. I denoised each of the five focal planes separately, detected calcium events with AQuA-Fiji and estimated their direction around a candidate ellipsoid body (EB) ring.

**[Open the analysis](reports/Explorer.html)** by downloading the repository, extracting it and opening `index.html` in a browser. Select **01** or **02**. At Z3, switch between **FAST → AQuA** and **原圖 → AQuA** to compare the same frame. **共同標點** jumps to the next frame with two measurements.

| Central plane | Duration | Registered raw + AQuA | FAST + AQuA | Median difference on shared frames |
|---|---:|---:|---:|---:|
| 01 | 133.911 s | 54/706 | 542/706 | 83.3° (50 pairs) |
| 02 | 133.912 s | 6/705 | 499/705 | 11.6° (6 pairs) |

FAST increased the fraction of frames with a measurable direction. The large disagreement in movie 01 and the small overlap in movie 02 leave directional accuracy unresolved.

![AQuA directions before and after FAST on the same central plane](results/eb/coverage.png)

## Across focal planes and odor recordings

Use the four buttons in [Explorer](reports/Explorer.html) to compare the **same stack**. AQuA ran on maximum and mean projections after per-plane FAST. The weighted estimate combines directions from separately detected planes.

| Movie | Maximum | Mean | Weighted | Weighted with ≥2 contributing planes |
|---|---:|---:|---:|---:|
| 01 | 511/706 | 513/706 | 659/706 | 639/706 |
| 02 | 631/705 | 473/705 | 676/705 | 634/705 |

Each fraction counts frames with an accepted direction. On frames shared by the two projections, median absolute disagreement was 26.4° in 01 and 47.8° in 02. Higher coverage alone does not establish accuracy.

Choose **氣味 · TH / GH146** for the [TH](reports/Explorer.html#V1) and [GH146](reports/Explorer.html#V2) time courses. FAST → AQuA found 193, 425 and 537 brightness events in the three 696-frame public movies. TH-GFP is a structural marker. Both GH146-GCaMP6f movies came from the same fly. See the [stimulus comparisons](results/odor/windows.csv) and [methods](reports/EB.md#additional-analyses).

## Run without private TIFFs

Use Python 3.11 in the repository root.

~~~bash
python -m pip install -r requirements.txt
python -B code/verify_eb.py
python -B code/verify_extensions.py
python -B code/eb_demo.py
~~~

The two verification scripts recompute the reported measures from archived AQuA pixels. The demo runs the submitted FAST weights on a synthetic ring with known fluorescence. The [method and reproduction guide](reports/EB.md) also gives the end-to-end Fiji command, training settings and limitations.

[Frame counts](results/eb/coverage.csv) · [Events](results/eb/events.csv) · [Movie 01](results/eb/L08_frames.csv) · [Movie 02](results/eb/L09_frames.csv) · [Earlier projection benchmark](reports/Report.md)

The original laboratory TIFFs are private. The repository includes derived images, measurements and model weights. The [FAST implementation](https://github.com/FDU-donglab/FAST/tree/6f92663f7a36589507cac57c8d24cfd8adbce7b1) is adapted under [GPL-3.0](LICENSE). [AQuA-Fiji](https://github.com/yu-lab-vt/AQuA-Fiji/releases/tag/1.1.3) is a separate dependency.

