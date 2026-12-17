# HW5. Cell detection in malaria blood smears

11510IPT 553000 · Deep Learning in Biomedical Optical Imaging

[Analysis slides](./115080548_黃品喆_HW5.pdf) · [Notebook with results from all seven runs](./115080548_黃品喆_HW5.ipynb)

I compared YOLO26n, YOLO26s and YOLO26m on BBBC041. **YOLO26m** had the highest test mAP50–95 (0.6784). For CPU-only screening, I chose **YOLO26s** based on how well it detected infected cells and distinguished parasite stages on the validation set.

On the test set, YOLO26s flagged 367 of 393 infected cells (93.38% recall, 68.60% precision). It identified the correct stage in 316 cases. Half of the 26 missed infections were ring-stage cells that the model classified as uninfected red blood cells.

## Run in Google Colab

1. Save the course archive to `MyDrive/DL HW/bbbc041.zip`. The public dataset lacks the course’s training lists.
2. Select a GPU runtime and run the cells in order. Mount Google Drive when prompted. For a new run, enter `START`. The notebook reuses compatible checkpoints or resumes interrupted runs.

Under `MyDrive/DL HW/HW5_results/`, the notebook saves checkpoints in `runs/` and tables and plots in `analysis/`.

I trained the models on a Tesla T4 (Python 3.13.18, PyTorch 2.14.1+cu130) and measured end-to-end processing time on a 2.00 GHz Intel Xeon. To match my Ultralytics version on a fresh run, replace `'-U','ultralytics'` with `'ultralytics==8.4.236'` in the first install command.

## Dataset

We used image set BBBC041v1, available from the Broad Bioimage Benchmark Collection [Ljosa et al., Nature Methods, 2012].

The [BBBC041 images](https://bbbc.broadinstitute.org/BBBC041) are licensed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The slides and notebook show cropped images with reference and prediction boxes.
