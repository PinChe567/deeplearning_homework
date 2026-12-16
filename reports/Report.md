# Earlier benchmark of FAST on projected recordings

The [main assignment](EB.md) analyzes the May 26 recordings plane by plane with FAST followed by AQuA. The broader comparison below uses a separate model and projection workflow. Its L01 demonstration predates the May 26 analysis.

**IPT 553000 · Deep Learning in Biomedical Optical Imaging · Final project**

The test is whether self-supervised denoising preserves two quantities of interest in fly light-sheet microscopy. For navigation, it is the location of a bright region around a ring. For olfaction, it is the change in a regional time course during odor delivery.

**Finding.** Across 13 local recordings, correcting slow fading reduced the median absolute change in reference brightness from **3.56% to 0.38%**. Tracking the bright sector gave a different result. With identical XY alignment on the 24 stronger L01 frames, the two pixel halves disagreed by a median **1.09° before correction**, **1.57° after correction**, **1.47° with Gaussian smoothing** and **4.06° with FAST**. Both filters received corrected images. FAST also spread some of an added fluorescence pulse into the preceding frame. I would compare raw and corrected angles on aligned images and use a spatial Gaussian filter as the tracking baseline.

[Watch L01](../results/EB_tracking.mp4) · [Explore the 16 recordings](Comparison.html) · [See the validation results](../results/validation.png) · [Follow the angle over time](../results/phase.csv)

## 1. What Wang et al. did

[Wang et al. (2025), Nature Communications 16, 9396](https://doi.org/10.1038/s41467-025-64681-8) developed FrAme-multiplexed SpatioTemporal learning (FAST). Short exposures collect fewer photons. A longer exposure or a moving average can hide a short event. The paper asks whether a small network can use redundant information in neighboring pixels and frames while keeping up with acquisition.

### How a noisy movie supplies its own training targets

1. Take five successive frames from one plane. For each adjacent pair, randomly assign one member to the input and the other to the target. The four choices form the channels of `X` and `Y` in this implementation.
2. Inside each 2 × 2 block, sample two different edge-adjacent pixels. The release draws one of eight directed pairs. The same first mask samples the input and the full-scale prediction. The second samples the temporal target.
3. Use a small 2D U-Net to predict four frames at once. The released model has three feature levels, two pooling operations, grouped 3 × 3 convolutions, batch normalization, ReLU, nearest-neighbor upsampling and a final 1 × 1 convolution. With `C=4` it has **13,572 trainable parameters**. Window width `C` determines temporal context. Stride `S` determines overlap and computational cost.

Let $P=f(G_1X)$, $T=G_2Y$ and $Q=G_1(\operatorname{stopgrad}(f(X)))$. At each step the implementation minimizes

$$
L = \underbrace{\operatorname{MSE}(P,T)+
\sum_{k=1}^{10}\operatorname{MAE}(\mu_k(P),\mu_k(T))}_{\text{spatiotemporal loss}}
+\underbrace{\operatorname{MSE}(P,Q)}_{\text{scale consistency}}.
$$

Each $\mu_k$ averages one random 20 × 20 patch per frame. The patch term encourages consistent intensity trends. The full-resolution prediction supplies a detached target for the smaller image. This branch contributes no gradient. The method assumes that neighboring samples retain much of the underlying signal while their noise is less correlated. A displaced bright spot and compression artifacts can both violate that assumption.

### What the paper established

| Evidence in the article | Comparison and interpretation |
|---|---|
| Fig. 1d, 512 × 192 pixels, 5,000 frames, RTX A6000 | The authors reported 1,100.35 frames/s in that benchmark. Camera, transfer and display delay still matter for feedback. |
| Fig. 2, 8,000 mouse calcium frames, 155 annotated neurons in one dataset | Cellpose after FAST had recall 0.71 and F1 0.64. SUPPORT had slightly higher accuracy, 0.93 vs 0.92. Accuracy includes true negatives and can obscure missed cells. |
| Fig. 3, voltage imaging | The authors compared optical traces with electrophysiology and examined narrow simulated spikes. That temporal validation motivates the angular test below. |
| Fig. 4 and Supplementary Fig. 11 | The study extended to volumetric calcium imaging. In a separate simulation, SSIM dropped from 0.59 with no motion to 0.46 at 4–5 pixels of motion per step. |

Those are **published** results. The course implementation runs the authors’ model on other data. It makes no claim to reproduce the GPU benchmark or measure real-time control latency.

## 2. Transfer to fly imaging

| Input | Role | Frames used |
|---|---|---:|
| R60D05, L03 / L05 / L06 / L08 | Self-supervised training from individual z planes. Their projections are also shown as in-sample examples. | 1,480 volumes |
| R60D05, L01 / L02 / L04 / L07 / L09–L13 | Held-out recordings for descriptive evaluation | 3,812 volumes |
| [Video 1](https://video.igem.org/w/6Pa3Sqm3YFAzEAcJW8krwB) · TH-GFP | Structural reporter. The archived ImageJ reference is bleach-corrected. | 696 |
| [Video 2](https://video.igem.org/w/bhCd2DjM8qbRkZLh4yo2TJ) · GH146-GCaMP6f, run 03 | Three odors | 696 |
| [Video 3](https://video.igem.org/w/4mG6jqCpdgUfyZkwtrg5Cw) · GH146-GCaMP6f, run 04 | Four odors in the same fly as Video 2 | 696 |

The local data span eight acquisition dates from January to June 2026. The split is by recording. L04, L07 and L09 share dates with training runs, so animal-level independence is unknown. All three public recordings were excluded from fitting. Their ImageJ tables were reserved for evaluation.

**Input audit.** Of 5,297 local TIFF files, one was an unsequenced still and four were incomplete five-plane stacks (L02 indices 23–24, L04 indices 282–283). The remaining 5,292 volumes contain **26,460** 16-bit planes. The absent stack numbers were L01 12–13, L02 25–34, L04 284–293 and L09 20. No windows cross a missing or corrupt interval. L07 has no settings file. Its 66 timestamped stacks were read directly. Four local AVI/MP4 projections were excluded to avoid double counting. Durations follow acquisition timestamps even where folder labels disagree.

**Local processing.** Each 1024 × 1024 plane was area-averaged to 256 × 256. Training drew time-adjacent patches from a single z plane at a time. For evaluation the five binned planes were combined using a maximum projection at each time point. This gives one 2D movie per recording and discards depth information. All baselines see the same projection. The first pass omitted XY registration and bleaching correction. The follow-up reran all local projections with a fitted brightness trend before inference, then evaluated XY registration on L01.

**Public processing.** The [team archive](https://doi.org/10.5281/zenodo.23469212) contains the three frame streams and per-frame acquisition times behind the Wiki movies. All 2,088 frame indices and timestamps matched the corresponding ImageJ tables within 1 ms. The 640 × 640 false-color JPEGs were decoded to luminance and area-resized to 256 × 256. TH boxes come from its ROI JSON. GH146 boxes were mapped from the team’s two ROI-map SVGs to 1024-pixel coordinates, then rounded to the analysis grid. These previews are suitable for testing transfer to rendered video. Their colors, nonlinear display range, subsampling and compression prevent direct conversion back to photon counts.

### What was reused and what changed

| Component | This project |
|---|---|
| Reused code | [Pinned FAST release](https://github.com/FDU-donglab/FAST/tree/6f92663f7a36589507cac57c8d24cfd8adbce7b1). [fast.py](../code/fast.py) combines the active layers, U-Net, sampler, subimage builder and projection loss. |
| Paper versus repository | The Methods describe 3 × 3 pooling and a pool of 16 masks. The executable implementation uses 2 × 2 pooling and eight directed neighboring pairs. The executable choices are retained. The configured weight decay is 0.9 in the repository JSON. Here it is 0.0001 as in the paper. |
| Adaptations | Offline CPU training, batch of two random 64 × 64 patches, 2,400 steps, seed 123, random flips and rotations. Adam with AMSGrad, cosine learning rate from 0.001 to 0.0001. The paper reports 100 epochs with full stacks and a fixed learning rate. |
| Inference | Freeze the final model. Standardize each series with one mean and SD from its first eight valid frames, then invert that transform. `C=4`, `S=1`. Average overlapping predictions equally. The upstream test script halves old and new estimates recursively. Four frames span about 0.57 s at this sampling rate. Future frames enter estimates, so this version is offline. |
| Verification | On L01 and V2, the consolidated and upstream networks loaded the same weights. Outputs and seeded projection losses matched exactly on the checked four-frame inputs. The first nine output frames also matched when the upstream model was put in the same inference wrapper. |

## 3. Which signal survives denoising?

### Does the effect survive drift correction?

![Brightness drift, phase after XY registration, split-pixel angles and timing of added fluorescence](../results/validation.png)

**Reading the movie.** [EB_tracking.mp4](../results/EB_tracking.mp4) presents the same field and fixed grayscale limits (205–560 in binned camera units) in all four panels. The left pair shows the raw projection and the gain-corrected projection. The right pair uses that corrected projection as input. Each dot marks the direction of the fluorescence imbalance estimated after XY registration, mapped back to the displayed image. It need not be the brightest pixel. The heatmap clips colors below −2% and above 7% for display only. The two gray columns are missing stacks. There is no interpolation.

**Before filtering.** For each local projection, select pixels with moderate time-averaged intensity (35th–80th percentiles), excluding the 16-pixel border and, in L01, the candidate ring and its surroundings out to 1.7 times the radii. Split alternating 8 × 8 tiles between a fitting set and a monitoring set. Fit the frame median of the fitting set as $B(t)=a\exp(-t/\tau)+b$ with nonnegative amplitude and offset. Use five rounds of robust reweighting per candidate and select the least absolute residual across 96 log-spaced time constants spanning two sampling intervals to twice the recording duration. Multiply every pixel in frame $t$ by $B(0)/B(t)$ before FAST. This offline adaptation of [exponential bleach correction](https://imagej.net/plugins/bleach-correction) preserves within-frame intensity ratios. It assumes multiplicative drift without a separately measured camera black level.

The pipeline applies the gain only if the fit declines by at least 1%, $R^2$ is at least 0.5, the fitted baseline stays positive and gain stays at or below 1.7. These are analysis choices. Twelve out of 13 recordings passed. L12 stayed at gain 1. L09 was borderline with $R^2=0.502$. The model and all hyperparameters for denoising were held fixed. The iGEM preview intensities received no additional gain because the TH reference was already corrected and the GH146 previews use a nonlinear display scale.

- **Drift.** Compare the last 10% of valid frames with the first 10% using medians (minimum of three frames at either end). Across 13 recordings, absolute drift in the monitoring tiles fell from a median 3.56% to 0.38%. L01 went from −8.77% to +0.27% there, but the mean of the 16 aligned ring sectors went from −12.81% to −4.12%. The first second still has a pronounced brightness change. This reference cannot distinguish bleaching from illumination drift, motion or shared biological activity. Increased gain also amplifies noise. It cannot recover lost photons.
- **Movement.** On L01, use translation-only enhanced correlation coefficient registration of each corrected frame to the temporal mean. The crop is 136 × 136 pixels at (116, 120), filtered by the difference of Gaussian blurs at 1.3 and 8 pixels. Apply the same XY transform to all methods after filtering and before sector extraction. The fitted offsets span −1.34 to +0.97 pixels horizontally and −0.37 to +0.68 vertically. On the stronger frames, registration alone changed the corrected input angle by a median **11.70°**. Depth motion and tissue deformation remain possible.
- **Phase.** Use the same annulus and formula as below. Select the upper half of vector magnitudes from the aligned, corrected full input (cutoff 0.339 percentage point). This common mask is a display and comparison rule, with no biological detection threshold implied. FAST displaced the corrected angle by a median **15.82°**, Gaussian by **0.44°**. Even excluding the first second, the respective shifts were **20.39°** and **0.48°** over 19 retained frames. The median FAST magnitude ratio was 0.942. They quantify how much filtering changes the angle. No ground-truth heading was available.
- **Where to look.** At 1.14–2.09 s the apparent direction moves from about 103° to 77°. At 6.66–7.42 s it moves from about 94° to 64°. In this image convention 90° points down. In [the viewer](Comparison.html), choose **L01** and **Go to 7.42 s**. Stack 39 (7.415 s) gives 69.2° before correction, 63.6° after correction, 63.0° with Gaussian smoothing and 101.1° with FAST. The latter two estimates use the corrected image. Different depths show different structure, and the projection cannot establish a neural heading bump. The remaining fields lack a validated ring mask. Only L01 is scored for phase.

**How much does the brightness correction itself move the angle?** We held the XY transforms, annulus, timestamps and frame selection fixed. The median absolute angular change from the gain correction was **4.19°** on the stronger 24 frames and **12.35°** on the weaker 24. A common gain preserves pixel ratios within each frame. It can still change phase because the 20th-percentile baseline for each sector is estimated across time and changes when the gain is applied. The residual brightness trend inside the ring is one reason to keep both estimates.

[normalization.csv](../results/normalization.csv) gives one row per local recording. [phase.csv](../results/phase.csv) gives one row per valid L01 stack. `Raw` and `Input` share XY registration. Only `Input` has gain correction. For the comparison above, take the median of `gain_shift_deg` separately for `upper_half=1` and `upper_half=0`. Columns ending in `_split_gap_deg` measure the angular difference between disjoint pixel sets within a method. In [tests.csv](../results/tests.csv), `Input` also denotes the corrected projection. [recordings.csv](../results/recordings.csv) contains the initial run without either correction or alignment.

### Does a smoother movie predict the other half of the pixels?

Each 4 × 4 bin of the original TIFF has two disjoint 8-pixel checkerboards. For each half, average pixels within a plane, then take the maximum over the five planes. Measure the raw angle in each half first, then apply the same fitted gain to both halves. Score the central 144 × 144 pixels of a 160 × 160 crop, averaging the mean squared errors (MSE) from predicting half B with processed A and half A with processed B. Compare with the unfiltered cross-half MSE. Use all 48 volumes in L01 and the middle 16 volumes of the longest continuous segment in each of the other eight held-out recordings, 176 volumes in total. Each recording contributes equally to the median.

| Processing | Frame difference reduction¹ | Cross-half MSE reduction² | Recordings with lower MSE | Split angle gap, stronger 24 | Split angle gap, weaker 24 |
|---|---:|---:|---:|---:|---:|
| Raw, aligned for angle | — | — | — | 1.09° | 7.21° |
| Corrected only | 0.0% | 0.0% | Reference | 1.57° | 7.88° |
| Gaussian | 67.5% | 45.9% | 9/9 | 1.47° | 7.41° |
| Mean3 | 66.3% | 31.0% | 9/9 | 0.59° | 5.50° |
| FAST | 63.1% | **−33.8%** | 3/9 | 4.06° | 24.08° |
| FAST+LF | 63.5% | 25.4% | 9/9 | 2.24° | 7.44° |

¹ All valid pairs from nine held-out recordings. The first three numeric columns use corrected input as the reference. Only the angle comparisons include the raw condition. ² Median of $100(1-\mathrm{MSE}_{method}/\mathrm{MSE}_{input})$ on the selected windows. Negative reduction means higher error. Split-angle gaps use the same XY transforms and full-input mask, with each half using its own sector baselines. Correcting the drift did not reduce the split-angle gap in either half of L01. A smaller gap measures better repeatability, and both halves can share the same bias. Shared calibration, correlated pixels, differing sample locations, fewer photons in each half and maximum projection bias preclude a clean-target interpretation. Mean3 produces close agreement but mixes neighboring time points, which matters in the turn and pulse tests. On the full movies, pre-correction and post-correction FAST frame-difference reductions both round to 63.1%. The median regional correlation between FAST and its input falls from 0.965 to 0.900 after trend removal. Shared fading can inflate the original correlation.

### Can we time fast activity?

To isolate a known optical change, add a Gaussian spot (SD 6 pixels) to the middle 96 × 96 crop of the first 192 corrected L04 volumes. Its center amplitude is 15% of the first eight frames’ mean within a 5-pixel radius. Seven onsets are 24 frames apart, starting at zero-based frame 16. Test one-frame pulses separately from pulses with a 0.5 s exponential decay truncated at 16 frames. Subtract the paired output without the added signal and average within that radius. Values below are medians relative to the added ROI peak. The input illumination fit is fixed before adding the signal.

| Measurement | Corrected | Gaussian | Mean3 | FAST | FAST+LF |
|---|---:|---:|---:|---:|---:|
| One-frame pulse, at onset | 100% | 97.7% | 33.3% | 30.7% | 89.3% |
| One-frame pulse, one frame early | 0% | 0% | 33.3% | 21.8% | 4.4% |
| 0.5 s decay, at onset | 100% | 97.7% | 56.1% | 54.1% | 92.7% |
| 0.5 s decay, one frame early | 0% | 0% | 33.3% | 31.3% | 5.5% |

The apparent pre-onset response results from the offline temporal context. These are controlled fluorescence additions on one real background. No spike times were measured. At about 5.26 volumes/s (190 ms between volumes), this pipeline can report regional calcium changes. Estimating firing would require an independently calibrated spike-inference method and validation against matched measurements. The results are descriptive, with no test of significance across flies.

### Original run before drift correction

The results below preserve the initial model evaluation. The ring comparison here uses unregistered, uncorrected images, so its frame selection and reference angles differ from the follow-up above.

#### A ring-shaped feature in R60D05

![One projection and a 16-sector time course from L01](../results/ring.png)

L01 was selected visually because a ring is visible. On the 256 × 256 projection I placed an elliptical annulus at (116, 120), with radii 35 and 26 pixels and radial limits 0.68–1.30 times those radii. Sixteen equal-angle sectors start at image right and proceed clockwise. For each method and sector, fluorescence change is relative to the sector’s own temporal 20th percentile. If $d_k$ denotes that change and $\theta_k$ is the sector center, the complex first harmonic is

$$
z(t)=\frac{1}{16}\sum_{k=1}^{16}d_k(t)\exp(i\theta_k).
$$

Its angle describes the direction of the intensity imbalance. Its magnitude describes the strength of that imbalance. Since phase is unstable near zero, the comparison uses the 24 of 48 frames at or above the median input magnitude. The median absolute wrapped shift from the input was **10.96° for FAST**, **4.17° for Mean3**, **0.14° for Gaussian** and **1.30° for FAST+LF**. The FAST median amplitude ratio was 1.084. The gray strip marks a gap in the acquisition.

This is an image-based stability check on one selected field. There is no synchronized landmark heading, validated pose label or anatomical segmentation in this analysis. Global fading, movement and uneven background can rotate the measured vector. A claim about upright versus inverted navigation would require registration, anatomical validation and synchronized behavior.

### A test with known angles

![Simulated rotating signal, trajectory and post-jump error](../results/turns.png)

The controlled movie has 100 frames of 128 × 128 pixels. An elliptical ring carries a spot moving 2.5° per frame with extra 90° jumps at zero-based indices 20, 40, 60 and 80. Three noise draws use seeds 21, 22 and 23. A clean intensity $I$ yields $\mathrm{Poisson}(100I)/100 + \mathcal{N}(0,0.025^2)$. Results are averages over the three draws. The clean movie is used solely for scoring.

| Method | PSNR (dB) ↑ | SSIM ↑ | Slow motion MAE ↓ | First post-jump MAE ↓ | Post-jump amplitude / clean |
|---|---:|---:|---:|---:|---:|
| Noisy input | 24.80 | 0.318 | 1.20° | 1.11° | 1.001 |
| Gaussian | **35.71** | **0.880** | 1.19° | **0.96°** | 0.994 |
| Mean3 | 29.45 | 0.568 | **0.66°** | 25.80° | 0.731 |
| FAST | 29.05 | 0.654 | 2.60° | 28.49° | 0.719 |
| FAST+LF | 30.48 | 0.667 | 1.24° | 1.78° | 0.990 |

PSNR is $10\log_{10}(1/\mathrm{MSE})$ with unit peak. SSIM uses an 11-pixel Gaussian window, standard deviation 1.5, unit range and valid centers. Angular MAE is the mean absolute wrapped deviation of the first harmonic of sector intensities from the true angle. Slow frames lie at least four indices from every jump. Jump error uses only the first new frame at each jump. Amplitude is relative to the clean sector harmonic on those same frames.

**Why the result matters.** Four-frame windows can contain both old and new angles. The reconstructed image can be closer to the clean image over most pixels while its localized peak sits between the two positions. Here the input phase is already robust because each sector averages many pixels. Gaussian smoothing is a strong baseline for this broad, smooth simulated spot. These numbers apply to the present model and test signal.

**Extension tested here.** Let $Y$ be FAST’s output and $X$ the input. Compute $Y_{\mathrm{LF}}=Y+G_{\sigma=3}*(X-Y)$, where $G$ is a frame-wise spatial Gaussian in analysis pixels. This returns the broad component of each frame while retaining FAST’s finer-scale output. It reduces jump bias here but also restores low-frequency movement and bleaching. This postprocessing was designed after inspecting pilot outputs. An independent fast-motion dataset would be needed before adopting it.

### Three AeroSense movies

![Matched video and ImageJ time courses in all three public recordings](../results/videos.png)

| Recording | FAST reduction in frame differences | Median FAST vs ImageJ trace r | ROI × odor windows |
|---|---:|---:|---:|
| V1 · TH-GFP | 52.0% | 0.988 | 5 × 3 |
| V2 · GH146 · three odors | 61.4% | 0.998 | 4 × 3 |
| V3 · GH146 · four odors | 59.2% | 0.987 | 4 × 4 |

The full traces use the 8–16 s baseline. For each odor, the event table instead uses the mean from 10 s to 2 s before onset. For each trace we compute $100(F/F_0-1)$ and average over the exposure, excluding the right endpoint. The three-odor windows are 20–40, 60–80 and 100–120 s. The four-odor windows are 20–35, 55–70, 90–105 and 120–132 s. This follows the [team’s timing protocol](https://2026.igem.wiki/nthu/experiments.html#fly-lightsheet). The archived 6 fps playback rate would put the windows at incorrect positions.

**High correlation can hide amplitude bias.** During the first isopentyl acetate presentation in V2, the middle ROI rose **2.54%** in the original ImageJ data. The display movie gave **10.55%**, FAST gave **12.45%** and FAST+LF gave **10.54%**. All 28 GH146 ROI-by-odor mean changes after FAST had the same sign as their ImageJ counterpart, yet the mean absolute difference was **3.11 percentage points**, compared with **2.75** for unfiltered video. The baseline sign already matched all 28. Use original measurements to report biological effect sizes. TH-GFP is a structural control for processing here. The two GH146 recordings and their many regions represent one animal.

### All 16 recordings

![Frame difference reduction and regional correlations for every recording](../results/overview.png)

The summary takes the median across the **nine held-out local recordings**, giving equal weight to each. The four training recordings and the three public previews are identified separately in [recordings.csv](../results/recordings.csv).

| Method | Reduction in frame differences | Median regional r | Regional first-difference r |
|---|---:|---:|---:|
| Gaussian, σ = 1 px | 67.5% | >0.999 | >0.999 |
| Mean3, centered | 66.4% | 0.992 | 0.284 |
| FAST | 63.1% | 0.965 | 0.324 |
| FAST+LF | 63.1% | >0.999 | 0.999 |

- **Frame difference** is the median across valid adjacent pairs of the spatial RMS of their pixel differences. Reduction is $100(1-D_{out}/D_{in})$. Smaller changes can reflect lower noise, slower apparent motion or both. Real-data PSNR and SSIM would require a clean target.
- **Regional r** is the median Pearson correlation with the input across 49 fixed 32 × 32 squares. **First-difference r** pools the time differences of those regional means, excluding gaps. It reduces the influence of slow shared drift. Noise also contributes to these differences.
- These metrics use the inner 224 × 224 field, excluding 16 pixels at each edge where padding can produce visible bands. The ImageJ comparison uses the mapped ROI boxes. Mean3 uses the two available frames at the ends of each segment. The CSV also reports spatial correlation of time-averaged images and percent mean intensity bias.
- High agreement is expected for methods that explicitly retain broad input variations. None of the agreement metrics alone identifies the most accurate method.

## 4. Conclusion and next experiment

For the current data I would review raw and corrected movies together. For a candidate EB signal, I would align the frames, check the sensitivity of the angle to gain correction, and compare the corrected trace with a spatial Gaussian filter. Its split-angle agreement was similar to correction alone and its timing was closer to the added pulses than FAST. The stronger spatial smoothing could hide smaller features. I would report odor amplitudes from original fluorescence measurements. This model improved simulated image PSNR while distorting rapid changes.

For a future EB experiment, synchronize bar angle, ball motion and stack timestamps. Compare angular offset, peak amplitude and lag around repeated landmark jumps after image registration. Keep complete animals out of training and examine steady tracking separately from the first post-jump frames. This tests which component of apparent lag comes from processing before interpreting it as physiology.

## 5. Reproduction details

The commands below rebuild the earlier projection experiment. For a full rebuild, keep the private acquisition tree intact and use a fresh scratch directory. The local path shown here assumes that this repository sits next to the `data` directory. On other systems point `--local` at the lightsheet folder. The entire fit requires the private data. Public evaluation uses the supplied weights.

~~~bash
python -B code/prepare.py scratch --local ../data/lightsheet --public
python -B code/run.py scratch --train
python -B code/analyze.py scratch --demo --weights scratch/retrained.pt --figures
python -B code/bleach.py scratch --weights scratch/retrained.pt
python -B code/validate.py scratch --local ../data/lightsheet --weights scratch/retrained.pt
python -B code/visualize.py scratch
python -B code/explorer.py scratch --out reproduced/Comparison.html
~~~

To repeat inference without fitting, omit `--train` and `--weights scratch/retrained.pt`. The output directory is `reproduced/`. The scratch folder contains arrays for analysis, including denoised movies named `*_fast.npy`. Keep both directories outside version control. For a public subset, the tables and figures include only the available recordings. The data checksum for each local recording is computed over the chronologically concatenated source TIFF bytes, including incomplete files. Public SHA-256 values describe the compressed frame streams. The Zenodo package is checked against MD5 `15f09eaf0920174ef74f9bf71f510f5d`.

Tested on Windows with Python 3.11.9, PyTorch 2.13.0 CPU, OpenCV 5.0.0.93, NumPy 2.4.6 and Matplotlib 3.11.1. Small numerical differences between builds are possible. The follow-up used imageio-ffmpeg 0.6.0 for H.264 encoding. The viewer has all 48 L01 snapshots and 12 snapshots for each other recording. It plots every valid time point with regional intensity changes rounded to 0.01 percentage point. L01 shows raw, corrected, Gaussian and FAST angles on the same aligned projections. Selecting a sector changes its trace and leaves the ring-wide estimate unchanged. Local squares use their first eight frames as baseline. On L01 the 16 clickable sectors use the 20th percentile of each trace and a shared XY registration. The condensed video uses the original positions for display and computes phase after registration. Scratch files ending in `_trend.npz` and `_normfast.npy` hold the gain curve and corrected FAST output respectively. The public-only commands work without the private TIFFs.

### Sources and attribution

- Wang Y. et al. (2025). [Real-time self-supervised denoising for high-speed fluorescence neural imaging](https://doi.org/10.1038/s41467-025-64681-8). *Nature Communications* 16, 9396. See Figs. 1–4, Methods, Supplementary Figs. 2–4 and 11, and Supplementary Tables 1–2.
- [FDU-donglab/FAST](https://github.com/FDU-donglab/FAST/tree/6f92663f7a36589507cac57c8d24cfd8adbce7b1), GPL-3.0. Source modules are `models/baseLayers.py`, `models/Unet_Lite.py`, `models/loss/loss.py` and `datasets/data_process.py`. The sampling routine credits [Neighbor2Neighbor](https://github.com/TaoHuang2018/Neighbor2Neighbor). The training and overlap logic were adapted from `datasets/dataset.py`, `train.py` and `test.py`. Changes are documented above and in the source.
- Huang P. C., Charng C.-C., Fang Y.-C., Chou C.-T. & Chen I.-J. (2026). [AeroSense: Research Data and Modelling Outputs — NTHU iGEM 2026](https://doi.org/10.5281/zenodo.23469212), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptations include grayscale conversion, resizing, filtering and replotting of [Videos 1–3](https://2026.igem.wiki/nthu/results.html#fly-lightsheet-results) and associated measurements. R60D05 images are derived from the laboratory’s separate private recordings.
- Miura K. [Bleach Correction](https://imagej.net/plugins/bleach-correction), ImageJ. The fitted reference mask, gain safeguards and validation design are project adaptations.
- Seelig J. D. & Jayaraman V. (2015). [Neural dynamics for landmark orientation and angular path integration](https://pubmed.ncbi.nlm.nih.gov/25971509/). *Nature*. Motivation for relating a ring signal to independently tracked orientation.
- Rupprecht P. et al. (2021). [A database and deep learning toolbox for noise-optimized, generalized spike inference from calcium imaging](https://pubmed.ncbi.nlm.nih.gov/34341584/). *Nature Neuroscience*. Context for distinguishing fluorescence from firing.
