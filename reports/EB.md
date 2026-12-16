# FAST and AQuA on two LED recordings

[Project overview](../README.md) · [Interactive viewer](Explorer.html) · [AQuA event table](../results/eb/events.csv) · [Detection stages](../results/eb/stages.csv)

## Question and experimental unit

Can the self-supervised denoiser in [Wang et al., Nature Communications 16, 9396 (2025)](https://doi.org/10.1038/s41467-025-64681-8) increase the number of measurable calcium directions without changing those directions? This is the course option to run the paper's code on another dataset. Figure 4 of the paper shows mouse astrocyte events. The fly EB ring and angular readout are my extension.

The two R60D05 light-sheet acquisitions on May 26, 2026 contain 1,411 readable volumes and 7,055 single-plane images. Each volume has five 1,024 × 1,024 planes at 488 nm. Acquisition times come from the TIFF filenames, about 190 ms per volume. Both recordings run from stack 0 through 705. Movie 02 lacks stack 20, so the first 20 volumes and the remaining 685 were processed as independent time series. There is no interpolation. The central plane Z3 provides a matched comparison in both movies. All five planes have separate FAST-to-AQuA outputs. Neighboring planes may contain the same event and are not biological replicates.

## What changed after denoising?

![Central-plane detection and paired angular disagreement](../results/eb/coverage.png)

| Z3 measurement | 01 raw | 01 FAST | 02 raw | 02 FAST |
|---|---:|---:|---:|---:|
| AQuA events | 16 | 159 | 1 | 85 |
| Frames with any event pixels | 70 | 607 | 6 | 542 |
| No event pixels | 636 | 99 | 699 | 163 |
| Registration fallback among frames with events | 0 | 0 | 0 | 0 |
| Fewer than 8 positive pixels | 5 | 16 | 0 | 34 |
| Directional concentration below 0.35 | 11 | 49 | 0 | 9 |
| Frames with an accepted direction | 54 | 542 | 6 | 499 |
| Accepted fraction | 7.6% | 76.8% | 0.9% | 70.8% |

### What the dots mean

AQuA finds events with spatial and temporal support. An event can span many frames and multiple events can share one frame. A frame with no dot may contain no detected event, a poor registration, too few positive pixels or directions that cancel one another. The table applies these exclusions in that order. A missing file is a separate category. Counts use all readable frames as the denominator.

The upper two rows of plots show the measured directions. The lower plots compare only frames accepted by both pipelines, using the shorter path around a circle. For example, 359° and 1° differ by 2°. The median disagreement was 83.3° across 50 shared frames in movie 01. Two pairs differed by 22.5° or less. The corresponding median was 11.6° across just six shared frames in movie 02. All six came from 107.130–108.080 seconds. They cannot establish agreement for the whole movie.

For a close look, open [movie 01 at stack 232](Explorer.html#L08-232). At 44.067 s, the registered raw estimate was approximately 73° and the FAST estimate was approximately 160°. At [stack 566 in movie 02](Explorer.html#L09-566), the estimates were approximately 78° and 73°. Toggle the detector input, inspect the colored pixels and compare the two angles. Angles are relative to the image, increasing clockwise from the right. No synchronized LED position or fly heading was available.

## How the paper was adapted

| Stage | Implementation |
|---|---|
| Input | Average 4 × 4 pixels, translate each frame using fixed XY transforms and crop a 144 × 144 region around the candidate ring. Time and z remain separate. No maximum projection or time averaging precedes FAST. |
| Training | Pool ten plane time series from these two movies as training samples for one fluorescence channel. Both movies participate in fitting. Results are within-recording estimates. |
| FAST | The [authors' model and sampler](https://github.com/FDU-donglab/FAST/tree/6f92663f7a36589507cac57c8d24cfd8adbce7b1) are in [fast.py](../code/fast.py). The 2D network has three 64-channel feature levels, grouped convolutions, two downsampling stages, no highest-resolution skip and 13,572 trainable parameters. C = 4 frames and inference stride = 1. |
| Optimization | Batch size 1, 100 epochs, Adam with AMSGrad, learning rate and weight decay both 0.0001, seed 123. Each CPU epoch samples four 64 × 64 training patches per plane series, 40 updates per epoch and 4,000 updates total. All time points are covered over the fit. This sampling budget differs from the paper's full-image passes. |
| Event detection | [AQuA-Fiji 1.1.3](https://github.com/yu-lab-vt/AQuA-Fiji/releases/tag/1.1.3), preset 1, minimum connected area 4 pixels, intensity threshold scale 7 and Gaussian sigma 0.2. These three settings come from the paper's single-plane Methods. Raw Z3 and denoised Z3 use the same processing. |
| Departures | The Fiji implementation differs from MATLAB AQuA. Binning changes the physical size of a pixel. Z3 is the central fly plane, whereas the paper illustrated plane 15 of 25. The paper's separate volumetric clustering procedure is outside this single-plane test. |

### FAST training pairs and loss

Each training patch contains five consecutive frames. For each adjacent pair, a random swap assigns one member to X and the other to Y. The sampler selects two neighboring pixels in each 2 × 2 block. It reuses the first mask for the input and the full-resolution prediction. A 90° rotation or a flip augments the patch. The released code implements eight directed pairs and 2 × 2 pooling. The Methods text describes 16 masks and 3 × 3 pooling. This project retains the executable implementation.

Let P be the prediction on the sampled input, T the complementary noisy target and Q the sampled prediction from the full-resolution input with its gradient stopped. The training objective sums MSE(P,T), ten absolute differences of 20 × 20 patch means between P and T, and MSE(P,Q). The patch term uses the mean over channels for each crop. The model standardizes each plane using the first eight valid frames and averages overlapping estimates within each uninterrupted recording segment. The [loss history](../results/eb/loss.csv) and [checkpoint](../results/eb/eb_fast.pt) belong to this experiment. The earlier projection comparison uses a different checkpoint.

### Registration and ring geometry

The fixed [alignment table](../results/eb/alignment.csv) is an input to this analysis. Translation estimates came from enhanced correlation coefficient registration on band-pass filtered images of the central planes. Planes 2–4 use individual refinements. Planes 1 and 5 use the common translation. A nonpositive score indicates a fallback. In binned image coordinates, the center and semiaxes are (133, 118, 33, 38) for 01 and (121, 117, 32, 38) for 02. These ellipses were selected from image contrast and are candidate anatomical masks.

AQuA receives the center 112 × 112 pixels of each registered plane. The ring extends from 0.55 to 1.30 times the nominal elliptical radius. Intensities are multiplied by 16 and rounded to unsigned 16-bit values with a range check, using the same scale for both conditions. The detector uses the measured interval in seconds. For the 20-frame segment before the gap, the baseline window and cut are 5 and 20 frames. The remaining segments use 25 and 200. The plugin uses Monte Carlo bias estimation, so fresh detector runs can differ near a threshold. Archived masks preserve this run.

### Angular readout and quality checks

For each pixel, define the image angle as atan2((y − cy)/ry, (x − cx)/rx). Within the event mask weight each pixel by its positive AQuA ΔF. The argument of the weighted sum of unit vectors gives the direction. Its magnitude divided by total weight gives R. An accepted point needs a valid registration, at least eight positive pixels and R ≥ 0.35. These are additional angular criteria chosen for this project. They do not affect which events AQuA detects. The viewer also offers per-event markers. The peak of a single event is the frame with its largest sum of positive ΔF.

A separate 16-sector heatmap uses each sector's temporal 20th percentile as its baseline. The optional blue direction is the phase of the first circular harmonic of sector ΔF/F₀. This estimate exists outside detected events and can move rapidly at low amplitude. The orange points alone show accepted AQuA directions. Near 0° and 360°, wraparound is continuous.

## Interpretation and a testable next step

**Coverage increased, but the angular estimates remain uncertain.** FAST alters the local noise distribution. AQuA estimates noise from the input it receives, so a fixed threshold multiplier may select different pixels after denoising. At Z3 in movie 01, estimated noise variance fell from about 3.87 × 10⁻⁶ to 1.54 × 10⁻⁶ in the detector's transformed units. This is one reason that extra detections alone cannot establish biological sensitivity. More than half the annulus was active in 26 accepted FAST frames of movie 01 and four of movie 02. Global brightness changes or motion could dominate those estimates.

I would inject moving sectors of known angle and duration into held-out background movies, fit FAST on different recordings and compare the two pipelines at matched false-positive rates. I would measure circular error, missed events and inferred activity before onset. This would separate an improvement in angular localization from a change in detection threshold. The present recordings cannot establish that a detected event tracks heading.

## Reproduce the analysis

From the repository root with Python 3.11, install the [Python dependencies](../requirements.txt). The numerical audit alone needs only NumPy. It reconstructs all accepted angles from saved event coordinates and weights, checks every gap and reference angle and confirms all coverage counts.

~~~bash
python -m pip install -r requirements.txt
python -B code/verify_eb.py
python -B code/eb_plot.py
python -B code/eb_demo.py
~~~

The demo runs the same checkpoint on a separate synthetic 160-frame ring with four known pulses. In the recorded CPU run, pixel RMSE over the entire synthetic crop rose from 6.749 to 23.424 after FAST. The weights did not generalize well to this synthetic intensity pattern. This is a stress test, separate from the fly results.

### End-to-end demo with AQuA

Install [Fiji](https://fiji.sc/), a JDK with javac and the official [Aqua-1.1.3.jar](https://github.com/yu-lab-vt/AQuA-Fiji/releases/download/1.1.3/Aqua-1.1.3.jar). Use an ordinary desktop session since the plugin initializes Swing components. The batch driver calls the plugin's detection stages without opening its interactive workflow. Tested with JDK 8, ImageJ 1.54p, commons-math3 3.6.1 and mines-jtk 20151125. The driver checks the JAR's SHA-256 digest. In the commands below, replace the three example paths with the local Fiji folder, JDK bin folder and JAR file.

~~~bash
python -B code/eb_demo.py --fiji "Fiji.app" --jdk "jdk8/bin" --aqua "Aqua-1.1.3.jar"
~~~

In the archived demo run, the four simulated directions were 45°, 145°, 240° and 320°. AQuA found nearby peaks of 42.8°, 144.4°, 239.5° and 318.2° at frames 29, 64, 99 and 134. A fifth detection peaked at frame 159, where no pulse was injected. An edge effect is one possible explanation. This single controlled run illustrates why image error, event counts and angle accuracy need separate checks. [Archived synthetic readout](../results/eb/demo_angles.csv).

The resulting `reproduced/demo/demo_angles.csv` comes from synthetic input → FAST → AQuA → angular readout. The original fly TIFFs are unnecessary for this test.

### Full analysis with the laboratory files

The private TIFFs are excluded. Use the original directory tree and an empty scratch folder. The pinned checksums protect against applying a saved transform to the wrong input. To retrain, append `--train` to the second command. Otherwise the supplied checkpoint is used.

~~~bash
python -B code/prepare.py scratch --local "../data/lightsheet"
python -B code/eb_fast.py scratch scratch/planes
python -B code/eb_aqua.py scratch/planes --fiji "Fiji.app" --jdk "jdk8/bin" --aqua "Aqua-1.1.3.jar" --modes fast
python -B code/eb_aqua.py scratch/planes --fiji "Fiji.app" --jdk "jdk8/bin" --aqua "Aqua-1.1.3.jar" --modes raw --planes 3
python -B code/eb_angles.py scratch/planes
python -B code/verify_eb.py reproduced/results/eb
python -B code/eb_page.py
python -B code/eb_plot.py reproduced/results/eb
~~~

A fresh run writes to `reproduced/`. The separate projection pages and the February archive in the submission are historical comparisons. For these pages see the [earlier report](Report.md). The course submission uses [EbAqua.java](../code/EbAqua.java) to run the original author-distributed Fiji plugin and [eb_angles.py](../code/eb_angles.py) to compute circular statistics.

## File guide

- [Detection stages](../results/eb/stages.csv) lists active regions, supervoxels, event counts, transformed noise variance and the SHA-256 digest of each input segment.
- [Coverage](../results/eb/coverage.csv) gives one row per plane and condition. [Event peaks](../results/eb/events.csv) are individual events. Event IDs are local to recording, plane and condition.
- [Movie 01](../results/eb/L08_frames.csv) and [movie 02](../results/eb/L09_frames.csv) each contain one row per original stack number and condition, including explicit blank measurements for missing data. Filter by `z` and `source` before plotting.
- Each `L*_z*.npz` file contains event pixel indices in the 112-pixel detector crop, ΔF weights, stack numbers, time, sector averages, registration scores and ellipse geometry. The archived event sample index points into the valid stack array.
- The main [viewer](Explorer.html) embeds both central planes. Keep its `media` folder for the other planes and the full comparison movies.

## Additional analyses

### Three ways to combine five depths

The [viewer](Explorer.html) preserves the time index when switching methods. Each input is the same set of five registered FAST outputs from the EB experiment. Two analyses project along depth at each time point and apply AQuA to the resulting movie. Maximum intensity projection (MIP) selects the brightest pixel at each location. Mean projection averages all five values. Both keep the ring mask, detector settings, time blocks and angular criteria above. A projection is excluded from angular measurement if any included plane used a registration fallback.

| Recording | Approach | AQuA events | Frames with any event | Accepted angles | Accepted with ≥2 contributing planes |
|---|---|---:|---:|---:|---:|
| 01 | Maximum | 183 | 592 | 511/706 (72.4%) | — |
| 01 | Mean | 76 | 543 | 513/706 (72.7%) | — |
| 01 | Weighted | — | 701 | 659/706 (93.3%) | 639 |
| 02 | Maximum | 184 | 675 | 631/705 (89.5%) | — |
| 02 | Mean | 70 | 535 | 473/705 (67.1%) | — |
| 02 | Weighted | — | 700 | 676/705 (95.9%) | 634 |

The **weighted** estimate combines the original per-plane detections at each time point. For every plane that passed the original quality checks, let W be total positive event ΔF, R the directional concentration and θ the measured direction. Sum the vectors W × R × exp(iθ) and divide by the sum of W over accepted planes. The argument gives the direction. Require a magnitude of at least 0.35. A single accepted plane can supply a direction. For 01 and 02, respectively, 20 and 42 accepted directions rely on only one plane. The number of frames with any event includes all five planes before angular screening.

Neighboring depths can record the same activity. Summing plane counts would double-count it. No 3D event count is inferred. In the weighted view the mean projection supplies the background, sector heatmap and optional blue marker. The orange point uses the separate detections. Color identifies the contributing depth. Where masks overlap, only the display color uses the largest positive pixel weight. Area counts the union in XY, while positive pixel counts and vector sums retain depth. The frame CSV identifies participating planes separately from event IDs.

The two projections agreed to a median absolute difference of 26.4° over 408 shared frames in 01 and 47.8° over 442 in 02. Weighted and mean estimates differed by 20.8° over 498 frames and 34.4° over 459 frames, respectively. Overlaps vary across comparisons. Bright outliers, diffuse activity or residual movement can affect these approaches differently. These analyses extend the course implementation and do not reproduce the paper's volumetric event clustering.

[Coverage](../results/combined/coverage.csv) · [Frame data](../results/combined/frames.csv) · [Agreement](../results/combined/agreement.csv) · [Events](../results/combined/events.csv) · [Detector audit](../results/combined/stages.csv)

### Odor responses in the public display movies

The [TH](Explorer.html#V1), [GH146 run 03](Explorer.html#V2) and [GH146 run 04](Explorer.html#V3) views report AQuA measurements only. No ring geometry is assumed. All 2,088 frames were processed. The public source and reference checks are described in the [earlier report](Report.md).

| Source | Marker | Last time | ROIs | Events | Frames with an event |
|---|---|---:|---:|---:|---:|
| V1 · Normalized_TH | TH-GFP | 132.013 s | 5 | 193 | 664/696 |
| V2 · MAX_03 | GH146-GCaMP6f | 132.013 s | 4 | 425 | 696/696 |
| V3 · MAX_04 | GH146-GCaMP6f | 132.012 s | 4 | 537 | 696/696 |

The archived 640 × 640 false-color JPEG streams were decoded to grayscale luminance and area-resized to 256 × 256. FAST used the earlier [transfer checkpoint](../results/fast.pt) trained on L03, L05, L06 and L08. The public movies were excluded from training. We use overlapping four-frame predictions at stride one without an added bleach correction or low-frequency restoration. Each movie supplies one display plane. No additional Z projection is possible from these files.

After FAST, a 2 × 2 spatial average gives the 128 × 128 detector grid. A constant offset of max(0, −minimum) across the entire movie avoids negative values, followed by multiplication by 16 and rounding to unsigned 16-bit. No framewise rescaling is applied. The detector mask is the union of the public ROI rectangles, excluding the TH background. ROI edges in the 1,024-pixel map are divided by eight and rounded to the nearest grid edge. AQuA-Fiji uses the same settings as the EB detector. The driver exports only pixels within the mask. The viewer can replace the background with the pre-FAST movie while retaining the FAST detections.

**Coverage** is the percentage of eligible pixels labeled by an event in each frame. Each stimulus window includes its start and excludes its end. Baseline is the immediately preceding window of equal duration. Means include all frames, including zeros. Coverage differences are in percentage points. An event crossing the boundary can appear in both distinct-event counts. Its peak, the earliest maximum of summed positive ΔF, is assigned to one frame.

The largest within-run increases in mean coverage were 6.92 percentage points for 3-octanol in V2 and 8.43 points for valeric acid in V3. Both GH146 recordings have some labeled pixels in every frame. Coverage and spatial distribution are more informative here than the presence of any detection. The two runs came from the same fly. TH-GFP provides a structural signal and also shows large brightness changes. The public videos have undergone intensity mapping and compression. Motion, detector edge effects and altered noise after denoising can affect the counts. These descriptive observations establish neither odor selectivity nor absolute calcium amplitude.

[Summary and checksums](../results/odor/summary.csv) · [Individual events](../results/odor/events.csv) · [Frame data](../results/odor/frames.csv) · [Stimulus windows](../results/odor/windows.csv) · [Sparse masks and weights](../results/odor/detections.npz)

### Reproduce the extensions

Run the offline check at the repository root. It reads the archived event pixels, checks the projected and combined directions, and rebuilds the odor occupancy and stimulus statistics.

~~~bash
python -B code/verify_extensions.py
~~~

For a fresh EB analysis, first finish the full laboratory workflow above through the per-plane exports. The two extra numeric keys 6 and 7 select MIP and mean projection files. Key 8 in the viewer is reserved for the weighted combination. They are not additional focal planes.

~~~bash
python -B code/project_z.py scratch/planes scratch/projections
python -B code/eb_aqua.py scratch/projections --fiji "Fiji.app" --jdk "jdk8/bin" --aqua "Aqua-1.1.3.jar" --planes 6 7 --modes fast
python -B code/combined.py scratch/projections
python -B code/eb_page.py
~~~

The public movie workflow can run separately without laboratory files. Replace the three dependency paths as above. For an existing download, replace --public with --zip and the archive path. These scripts first decode the public archive, then run FAST, AQuA and the table and movie export. The detector input digest covers the big-endian image bytes followed by the byte mask.

~~~bash
python -B code/prepare.py scratch/odor --public
python -B code/run.py scratch/odor --ids V1 V2 V3 --threads 3
python -B code/odor_aqua.py scratch/odor --fiji "Fiji.app" --jdk "jdk8/bin" --aqua "Aqua-1.1.3.jar"
python -B code/odor_build.py scratch/odor
python -B code/verify_extensions.py reproduced/results
~~~

For the integrated viewer, run `python -B code/eb_page.py` after both exports. For an odor-only rerun, first copy the submission's reports folder to reproduced/reports before the odor export. The page builder can then reuse the embedded central movies without private files. The verification script checks whichever extension directories exist. The delivered viewer requires the adjacent media directory.

## Sources

- Huang P. C., Charng C.-C., Fang Y.-C., Chou C.-T. & Chen I.-J. (2026). [AeroSense research data and modelling outputs](https://doi.org/10.5281/zenodo.23469212), NTHU iGEM, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted by grayscale conversion, spatial averaging, FAST denoising, event detection and time-aligned plotting.


- Wang et al. (2025). [Real-time self-supervised denoising for high-speed fluorescence neural imaging](https://doi.org/10.1038/s41467-025-64681-8), Fig. 4 and Methods.
- [FAST source, commit 6f92663](https://github.com/FDU-donglab/FAST/tree/6f92663f7a36589507cac57c8d24cfd8adbce7b1), GPL-3.0. The [local model](../code/fast.py) credits the original contributors.
- Wang et al. (2019). [Accurate quantification of astrocyte and neurotransmitter fluorescence dynamics for single-cell and population-level physiology](https://doi.org/10.1038/s41593-019-0492-2). [AQuA](https://github.com/yu-lab-vt/AQuA) and the authors' [Fiji releases](https://github.com/yu-lab-vt/AQuA-Fiji/releases).

