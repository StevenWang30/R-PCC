---
venue: ICRA
year: 2022
repo: StevenWang30__R-PCC
url: https://github.com/StevenWang30/R-PCC
commit: b30986b
paper: "R-PCC: A Baseline for Range Image-based Point Cloud Compression"
languages: Python, C++ (pybind11), CUDA
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/evaluate.py, docker/fetch_data.py, docker/suggested_fixes.patch
base_image: ubuntu:20.04
gpu_required: "yes"
data: "bundled KITTI scan; downloaded 109 KITTI raw frames (211 MB; 232 MB transferred)"
demo: compresses and decompresses scans with the authors' tools through files on disk, and measures rate and distortion with an independent script, next to Draco
run_command: "docker build -t rpcc:demo . && docker run --rm --init --gpus all rpcc:demo"
result: success
result_detail: "KITTI city (39 frames, 8 accuracies): bpp 2-5 % above Fig. 5, CD within 6 %, e.g. 3.98 bpp and 0.0100 m against 3.79 and 0.0100; range error never above the setting in 748 round trips; Draco 2.5-7 times worse in CD at equal bpp; Fig. 4 and Table I only partly matched (their accuracy is not stated)"
fixes: "PyTorch pinned to 1.10.2+cu113 (THC/THC.h); numpy < 1.24, scipy < 1.9, lz4 0.7.0; ChamferDistancePytorch submodule fetched at its recorded commit; cuSOLVER headers added"
image_size: 5.8 GB
build_minutes: 20
work_minutes: 112
date: "2026-12-27"
---

## Summary
R-PCC projects a LiDAR scan to a range image, predicts it from a ground plane and 100 clusters, and compresses the quantised residual. The released code reproduces the paper's main result, the rate-distortion curves of Fig. 5 on KITTI city, on a fixed 1-in-40 sample of the paper's own frame list. It also reproduces the advantage over Draco. The compressor comparison (Fig. 4) holds in order but not in all values, and Table I does not match outside the city scene. Detection and SLAM (Fig. 6) were not run.

## Repository
Four command line tools (`tools/compress.py`, `decompress.py` and their `_datalist` versions), a CUDA farthest point sampling operator and pybind11 helpers. `accuracy` (e) is the maximum range error; the code quantises with step 2e, which is the paper's "accuracy".

## Steps
1. The markers of Fig. 5 were decoded from the vector paths of the arXiv PDF. The paper does not list their accuracies. The CD values are about step/4 and F1 leaves 1 after the third marker, so they were read as e = 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.2.
2. The criterion was written before the first build. R1: range error <= e and no point lost. R2: bpp within 15 %, CD within 10 %, F1 within 0.05 and PSNR within 1.5 dB of Fig. 5 at all 8 markers. R3: Draco worse at equal bpp. S1-S4 (non-uniform, Draco values, Fig. 4, Table I) are reported and do not decide the result.
3. Data: lines 1, 41, 81, ... of the four `data/test_64E_KITTI_*.txt` lists (39 city, 27 residential, 14 campus, 29 road), read by HTTP ranges from the public KITTI bucket. The SharePoint link of the README was not used.
4. Build problems: 404 errors in the Debian bullseye security repository (moved to Ubuntu 20.04); a `tzdata` prompt; `cusolverDn.h: No such file or directory`; a first image of 11.4 GB because a layer was duplicated.
5. Two errors of our own script. A process pool hung after importing Open3D (now `spawn`). In the first KITTI run R1 failed (147 of 748): our numpy projection added 2 pi in single precision and the C++ code in double, so 1-3 border cells per frame differed. After the fix both projections are identical in 109 of 109 frames. The criterion was not changed and everything was run again; the other numbers hardly moved.

## Result
City, mean of 39 frames, FPS + plane, 100 clusters, BZip2; ours / Fig. 5. The reference is the back-projected range image, as in the paper.

| Setting | bpp | CD (m) | F1 (2 cm) | D2 PSNR (dB) |
| --- | --- | --- | --- | --- |
| uniform 0.005 | 6.13 / 5.95 | 0.0025 / 0.0025 | 1.000 / 1.000 | 97.9 / 97.0 |
| uniform 0.01 | 4.99 / 4.79 | 0.0050 / 0.0050 | 1.000 / 1.000 | 91.9 / 91.0 |
| uniform 0.02 | 3.98 / 3.79 | 0.0100 / 0.0100 | 1.000 / 1.000 | 85.9 / 85.1 |
| uniform 0.04 | 3.17 / 3.03 | 0.0196 / 0.0196 | 0.516 / 0.514 | 79.9 / 79.2 |
| uniform 0.08 | 2.53 / 2.43 | 0.0370 / 0.0374 | 0.266 / 0.259 | 74.3 / 73.5 |
| uniform 0.2 | 1.87 / 1.83 | 0.0740 / 0.0784 | 0.130 / 0.107 | 67.3 / 65.9 |
| non-uniform 0.005 | 4.57 / 4.47 | 0.0096 / 0.0116 | 0.866 / 0.747 | 87.5 / 85.2 |
| non-uniform 0.02 | 3.50 / 3.31 | 0.0168 / 0.0188 | 0.655 / 0.635 | 82.4 / 81.1 |
| Draco qp 10 | 2.87 / 2.58 | 0.0649 / 0.0654 | 0.016 / 0.015 | 67.5 / 67.9 |
| Draco qp 12 | 7.04 / 6.72 | 0.0177 / 0.0179 | 0.642 / 0.622 | 79.5 / 79.7 |

- R1 pass (748 of 748 round trips, largest excess 5e-6 m), R2 pass (8 of 8 in every column), R3 pass (Draco CD 2.5, 5.5, 7.1 and 3.6 times that of R-PCC at the same bpp).
- S1 fail by one value: non-uniform CD at 0.005 is 17 % lower (better) than in the figure; limit 15 %. S2 pass.
- S3 fail, 10 of 12 bars within 20 %. At e = 0.02 BZip2 gives 24.3, 24.3, 25.6, 20.2 (city, residential, campus, road) against 30.0, 28.5, 31.4, 19.6. At e = 0.04 it gives 30.5, 30.7, 31.7, 25.1. No single one of these two settings fits all scenes. The order BZip2 > Deflate > LZ4, with road lowest, holds.
- S4 fail, 6 of 16 cells within 20 % at the assumed e = 0.08. City agrees (FPS + plane 0.72 + 1.81 bpp against 0.65 + 1.74), but the residual part is much smaller than in the paper elsewhere (road 2.51 against 4.09). Plane models lower the mean city residual only slightly here (1.00 to 0.97 m; paper 0.70 to 0.56).
- Repeating e = 0.02 changes the bpp by 0.02 %. The `--cpu` path gives 3.976 against 3.978 bpp and the same CD.
- The tools' own `--eval` agrees with our script within 2 % (bundled scan).

```
R1 range error <= accuracy and no point lost: 748/748 round trips
R3 Draco CD / uniform R-PCC CD at the same bpp: [2.5, 5.5, 7.1, 3.6]
[demo] RESULT: PASS (needs R1, R2, R3)
```

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/StevenWang30__R-PCC.git
cd StevenWang30__R-PCC
docker build -t osrr/stevenwang30__r-pcc:demo .
docker run --rm --init --gpus all osrr/stevenwang30__r-pcc:demo      # bundled scan, about 3 min
python3 docker/fetch_data.py . <data>
docker run --rm --init --gpus all -u $(id -u):$(id -g) -v <data>:/data:ro -v <out>:/out -e OUT_DIR=/out \
    osrr/stevenwang30__r-pcc:demo python docker/evaluate.py --data /data   # about 10 min
```

## Limitations / notes
- **The error bound applies to the range image, not to the scan.** The 64 x 2000 projection drops 20-22 % of the KITTI points and moves the rest to cell centres. Against the raw scan, at e = 0.02, city CD is 0.060 m and F1 0.41 (0.010 m and 1.00 against the range image). The paper names this loss but Fig. 5 leaves it out. Its bpp is per range image point.
- DBSCAN: segmentation of one frame took 94-102 s on this CPU, so its Table I columns were skipped by the rule fixed beforehand. With the default settings `decompress.py` cannot read a DBSCAN file of the bundled scan (`TypeError: buffer is too small for requested array`), because it assumes `cluster_num` clusters.
- `--cpu` still needs a GPU: `segment_utils.py` calls the CUDA sampling operator in both branches.
- The tools' error checks build an `AssertionError` without `raise`, so they can never stop a run.
- Plain compressors on the quantised points gave 4.3, 5.2 and 2.9 (BZip2, Deflate, LZ4) against about 6.1, 7.6 and 3.9 in Fig. 4. The paper does not describe that baseline's data layout; ours is int16 x, y, z at a 4 cm step.
- Time: one bundled scan took 0.13 s to compress without loading (Quadro P3000, load about 1); not compared with the paper.
- Not run: detection and SLAM (Fig. 6), Oxford (registration), HKUST (guest link only), G-PCC, JPEG Range, arithmetic coding.
- Review: new round trips with a separate script that compares restored points with the raw scan along the same ray, without the repository's projection.
  File sizes agree. On two city frames at e = 0.02 every restored point outside the top row lies within e (1 mm tolerance) of a raw point. In the top row 428 of 94053 and
  347 of 95525 points have none nearby, with range errors of up to tens of metres: raw points reach about 4 to 5 degrees of elevation, and those above the 2 degree limit of the
  range image are put into its first row. This is part of the projection loss described above, not of the compression.
- `success` follows the criterion written beforehand (R1-R3, Fig. 5); Fig. 4 and Table I are matched only in part and Fig. 6 was not run.

## Test of this branch

2026-12-28, second computer (RTX 3090, 2 CPU cores), KITTI frames downloaded again. The upstream repository is unchanged (b30986b).

- **Changes to the scripts:** each criterion is printed with pass or FAIL; the limits are the same. The default demo no longer counts Fig. 5 cells for the
  example scan, which is not one of the scans of the figure. Fig. 4 is also printed for `accuracy` 0.04; S3 still uses 0.02.
- **Both demos twice**, the second time from a fresh clone of this branch: PASS each time. Example scan 3 to 4 minutes, KITTI 9 to 10 minutes.
  KITTI city, uniform: bpp 2.1 to 5.0 % above Fig. 5, CD between 0 and 5.9 % below, 748 of 748 round trips within the bound. S1, S3 and S4 fail as before
  (non-uniform CD at 0.005: 18 % lower than in the figure). The runs differ by less than 1 %, because the plane fits use random samples.
- **Setting of Fig. 4.** The plain compressors on the city points, int16 x, y, z, with other steps (BZip2, Deflate, LZ4; paper about 6.1, 7.6, 3.9):
  0.02 m: 3.4, 4.0, 2.5; 0.04 m: 4.3, 5.2, 2.9; **0.08 m: 6.0, 7.5, 3.8**; 0.16 m: 9.4, 11.5, 5.4. So the figure was probably made with
  `accuracy` 0.04. We found this after seeing the result. With it, R-PCC gives:

| Ours / Fig. 4, `accuracy` 0.04 | city | residential | campus | road |
| --- | --- | --- | --- | --- |
| BZip2 | 30.5 / 30.0 | 30.6 / 28.5 | 31.8 / 31.4 | 25.0 / 19.6 |
| Deflate | 25.5 / 25.0 | 26.0 / 23.6 | 28.0 / 26.9 | 20.9 / 16.5 |
| LZ4 | 13.2 / 12.6 | 12.8 / 11.9 | 14.2 / 13.2 | 10.9 / 9.2 |

  City, residential and campus are within 11 %, road is 18 to 28 % above: again 10 of 12 bars within 20 %. The introduction of the paper names 30x
  compression with 2 cm Chamfer distance; city has 30.5x and 1.95 cm here.
- **`suggested_fixes.patch`** (not applied in the image), tested on the example scan:
  - PyTorch 2.0.1 (CUDA 11.8), NumPy 1.24.4, SciPy 1.10.1: the released source stops with `THC/THC.h: No such file or directory`, the changed one builds, and
    compression, decompression and `--eval` give the usual values (3.03 bpp, CD 0.0098 m).
  - DBSCAN file (52 clusters, 63 s for the segmentation): the released `decompress.py` stops with the `TypeError`, the changed one restores it within the bound.
    Without the change, any `--cluster_num` up to the number of clusters also works (0, 10 and 40 tested).
  - Decompression with `--eval` and a wrong `accuracy` (0.05 instead of 0.02): exit code 0 before, 1 with `raise`. Correct uniform and non-uniform runs still pass.
    `compress_datalist.py --output` also hides errors of its threads; the patch reads their results (tested with an artificial fault).
  - `--cpu` with the GPU hidden: `No CUDA GPUs are available` before; with a farthest point sampling in NumPy, compression and decompression work. It chose
    the same 100 points as the CUDA operator (0.2 s).
- **Projection** (12 scans, no compression). Points above the first row (1.4 to 5.2 % of a scan) move by 0.15 m in the median and 0.21 m at most, because they
  are near the sensor. The errors of tens of metres in the notes above are differences of range along the ray of the restored point, not displacements.
  With other angles and rows in `Velodyne_HDL_64E.yaml` (kept points, mean of 12 scans; then example scan at `accuracy` 0.02):

| Angles, rows | kept | median move, points above the first row | file, example scan | CD to the raw scan |
| --- | --- | --- | --- | --- |
| -24.9 to 2, 64 (default) | 78.0 % | 0.15 m | 35535 bytes | 0.036 m |
| -24.9 to 5, 72 | 81.4 % | (almost none left) | 37649 bytes | 0.033 m |
| -23.6 to 2.5, 80 (file "unofficial") | 86.7 % | 0.07 m | 42640 bytes | 0.027 m |
| -24.9 to 5, 128 | 91.1 % | (almost none left) | 46856 bytes | 0.021 m |

- **Licences.** `setup.py` names the Apache License 2.0, but there is no licence file. ChamferDistancePytorch is MIT, Draco Apache 2.0. The example scan is from KITTI (CC BY-NC-SA 3.0).
