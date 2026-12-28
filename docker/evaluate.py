#!/usr/bin/env python3
"""Round trip of the R-PCC command line tools, measured independently from the files on disk.

evaluate.py               bundled KITTI scan, 8 accuracies, cross-check with the tools' own --eval
evaluate.py --data DIR    KITTI test frames from fetch_data.py: Fig. 5, Fig. 4 and Table I of the paper
Outputs go to $OUT_DIR (default: a temporary directory).
"""
import argparse
import bz2
import csv
import gzip
import multiprocessing
import os
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lz4
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parent.parent
CRITERIA = {  # R1-R3 were fixed before the first run and decide the result; S1-S4 are only reported
    "R1": "range error <= accuracy and no point lost in every uniform round trip",
    "R2": "uniform curve of Fig. 5: bpp within 15 %, CD within 10 %, F1 within 0.05, PSNR within 1.5 dB",
    "R3": "Draco has a larger CD than uniform R-PCC at the same bpp",
    "S1": "non-uniform curve of Fig. 5: bpp and CD within 15 %",
    "S2": "Draco curve of Fig. 5: bpp and CD within 15 %",
    "S3": "Fig. 4 at accuracy 0.02: order of the compressors, and all 12 bars within 20 %",
    "S4": "Table I at accuracy 0.08: all 16 FPS cells within 20 %, plane model lowers the city residual",
    "C1": "the tools' own --eval agrees with this script within 2 %",
}
LEVELS = [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.2]
SCENES = ["city", "residential", "campus", "road"]
H, W, V_MAX, V_MIN = 64, 2000, np.radians(2.0), np.radians(-24.9)  # Velodyne_HDL_64E.yaml
# Fig. 5 (KITTI city), decoded from the vector graphics of arXiv 2109.07717: bpp, CD, F1, D2 PSNR
FIG5_U = {0.005: (5.95, .0025, 1, 97.04), 0.01: (4.79, .005, 1, 91.02), 0.02: (3.79, .01, 1, 85.07),
          0.04: (3.03, .0196, .5139, 79.23), 0.06: (2.66, .0288, .3453, 75.87), 0.08: (2.43, .0374, .2591, 73.46),
          0.1: (2.27, .0455, .2054, 71.54), 0.2: (1.83, .0784, .1069, 65.93)}
FIG5_N = {0.005: (4.47, .0116, .7467, 85.18), 0.01: (3.88, .014, .7013, 83.66), 0.02: (3.31, .0188, .6351, 81.09),
          0.04: (2.8, .0279, .3772, 77.26), 0.06: (2.52, .0364, .2718, 74.47), 0.08: (2.33, .0444, .213, 72.35),
          0.1: (2.19, .0518, .1752, 70.69), 0.2: (1.79, .082, .1007, 65.65)}
FIG5_D = {10: (2.58, .0654, .0155, 67.89), 11: (4.35, .0344, .1025, 73.78),
          12: (6.72, .0179, .6215, 79.73), 13: (9.52, .0092, 1, 85.57)}
FIG4 = {"bzip2": (30.0, 28.5, 31.4, 19.6), "deflate": (25.0, 23.6, 26.9, 16.5), "lz4": (12.6, 11.9, 13.2, 9.2)}
FIG4_ACC = (.02, .04)  # not given in the paper: S3 uses 0.02, chosen beforehand; 0.04 was added later and fits better
TABLE1 = {"FPS+point": ((.6, 1.8, .7), (.51, 2.57, .57), (.93, 2.53, .93), (1.08, 4.05, .8)),
          "FPS+plane": ((.65, 1.74, .56), (.55, 2.55, .52), (.99, 2.53, .9), (1.11, 4.09, .81)),
          "DBSCAN+point": ((.56, 1.78, 1.68), (.43, 2.64, 2.35), (1.01, 2.54, 1.69), (1.03, 4.24, 2.39)),
          "DBSCAN+plane": ((.59, 1.76, 1.5), (.44, 2.64, 2.22), (1.08, 2.52, 1.67), (1.03, 4.26, 2.38))}
UNPACK = {"bzip2": bz2.decompress, "deflate": gzip.decompress, "lz4": lz4.loads}


def tool(name, *args):
    """Run one of the authors' tools and return what it prints."""
    cmd = [sys.executable, str(REPO / "tools" / name), "--lidar", "Velodyne64E", *map(str, args)]
    r = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout[-3000:]}")
    return r.stdout


def project(raw):
    """Range image as in cpp_modules.cpp (nearest return wins), written again in numpy, float32."""
    x, y, z = raw[:, 0], raw[:, 1], raw[:, 2]
    depth = np.sqrt(x * x + y * y + z * z)
    az = np.arctan2(y, x)
    az = np.where(az < 0, (az.astype(float) + 2 * 3.14159265).astype(np.float32), az)  # summed in double, as in C++
    el = np.arctan2(z, np.sqrt(x * x + y * y))
    col = np.floor((az / np.float32(2 * np.pi) * np.float32(W)).astype(float) + .5).astype(int) % W
    res = np.float32((np.float32(V_MAX) - np.float32(V_MIN)) / (H - 1))
    row = np.clip(np.floor(((el - np.float32(V_MIN)) / res).astype(float) + .5).astype(int), 0, H - 1)
    image = np.full(H * W, np.inf, np.float32)
    np.minimum.at(image, row * W + col, depth)
    image[~np.isfinite(image)] = 0
    r, c = np.divmod(np.flatnonzero(image), W)
    rng = image[image > 0]
    e, a = V_MIN + (V_MAX - V_MIN) * r / (H - 1), 2 * np.pi * c / W
    return rng, rng[:, None] * np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], 1)


def compare(ref, tree, normals, rec):
    d1, i1 = cKDTree(rec).query(ref)
    d2, i2 = tree.query(rec)
    recall, precision = (d1 < .02).mean(), (d2 < .02).mean()
    out = {"cd": (d1.mean() + d2.mean()) / 2, "f1": 2 * recall * precision / max(recall + precision, 1e-12)}
    if normals is not None:
        m1 = (np.einsum("ij,ij->i", ref - rec[i1], normals) ** 2).mean()
        m2 = (np.einsum("ij,ij->i", rec - ref[i2], normals[i2]) ** 2).mean()
        out["psnr"] = 10 * np.log10(3 * 59.7 ** 2 / max(m1, m2))
    return out


def sections(path, uniform, method, acc):
    """Sizes of the parts of an .rpcc file and mean |residual| after decoding it (uniform only)."""
    blob, parts, pos = path.read_bytes(), [], 0
    while pos < len(blob):
        n = struct.unpack_from("i", blob, pos)[0]
        parts.append(blob[pos + 4: pos + 4 + n])
        pos += 4 + n
    res = np.frombuffer(UNPACK[method](parts[-1]), np.int16)
    return {"rbytes": len(parts[-1]) + 4, "ibytes": len(blob) - len(parts[-1]) - 4, "nres": len(res),
            "res": np.abs(res * 2. * acc).mean() if uniform else np.nan}


def write_ply(path, pts):
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
    path.write_bytes((head + "property float x\nproperty float y\nproperty float z\nend_header\n").encode()
                     + pts.astype("<f4").tobytes())


def measure(job):
    scene, frame, runs, draco, tmp = job
    raw = np.fromfile(frame, np.float32).reshape(-1, 4)[:, :3]
    rng, ref = project(raw)
    tree, rows = cKDTree(ref), []
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ref))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=59.7, max_nn=12))
    normals = np.asarray(pc.normals)
    base = {"scene": scene, "frame": "/".join(Path(frame).parts[-2:]), "n_raw": len(raw), "n_img": len(ref)}
    for run in runs:
        packed = Path(run["dir"] + frame).with_suffix(".rpcc")
        row = {**base, "tag": run["tag"], "bytes": packed.stat().st_size,
               **sections(packed, run["uniform"], run["method"], run["acc"])}
        if run["decode"]:
            rec_file = Path(run["dir"] + "_dec" + str(packed)).with_suffix(".bin")
            rec = np.fromfile(rec_file, np.float32).reshape(-1, 4)[:, :3].astype(float)
            rec_file.unlink()
            row["n_rec"] = len(rec)
            if len(rec) == len(ref):
                err = np.abs(np.linalg.norm(rec, axis=1) - rng)
                row.update(max_err=err.max(), n_over=int((err > run["acc"] + 1e-4).sum()))
            row.update(compare(ref, tree, normals, rec))
            if run["tag"] == "uniform_0.02":
                vs = compare(raw, cKDTree(raw), None, rec)
                row.update(cd_raw=vs["cd"], f1_raw=vs["f1"])
        rows.append(row)
    if draco:
        stem = Path(tmp) / f"{scene}_{Path(frame).parts[-2]}_{Path(frame).stem}"
        ply, drc, dec = stem.with_suffix(".ply"), stem.with_suffix(".drc"), Path(f"{stem}_dec.ply")
        write_ply(ply, ref)
        for qp in FIG5_D:
            for cmd in (["draco_encoder", "-point_cloud", "-qp", str(qp), "-i", str(ply), "-o", str(drc)],
                        ["draco_decoder", "-i", str(drc), "-o", str(dec)]):
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            rec = np.asarray(o3d.io.read_point_cloud(str(dec)).points)
            rows.append({**base, "tag": f"draco_{qp}", "bytes": drc.stat().st_size, "n_rec": len(rec),
                         **compare(ref, tree, normals, rec)})
        for f in (ply, drc, dec):
            f.unlink()
        for acc in FIG4_ACC:  # same step (2 * accuracy) as the residuals
            ints = np.rint(ref / (2 * acc)).astype(np.int16)
            for name, pack in (("bzip2", bz2.compress), ("deflate", gzip.compress), ("lz4", lz4.dumps)):
                rows.append({**base, "tag": f"plain_{acc}_{name}", "bytes": len(pack(ints.tobytes()))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--dbscan", action="store_true", help="also the DBSCAN columns of Table I (slow)")
    opt = ap.parse_args()
    out = Path(os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="eval_"))
    frames = {"example": [str(REPO / "assets/example_data/example.bin")]}
    if opt.data:
        frames = {s: [f"{Path(opt.data).resolve()}/{ln}" for ln in (Path(opt.data) / f"{s}.txt").read_text().split()]
                  for s in SCENES}
    first = next(iter(frames))

    runs = []

    def run(tag, scenes, acc, *args, seg="FPS", model="plane", method="bzip2", uniform=True, decode=True):
        d = str(out / tag)
        flags = ["--accuracy", acc, "--segment_method", seg, "--model_method", model, "--basic_compressor", method]
        flags += [] if uniform else ["--nonuniform"]
        src = [f for s in scenes for f in frames[s]]
        lst = out / f"{tag}.lst"
        lst.write_text("\n".join(src) + "\n")
        tool("compress_datalist.py", "--datalist", lst, "--output_dir", d, *flags, *args)
        if decode:
            lst.write_text("\n".join(str(Path(d + f).with_suffix(".rpcc")) for f in src) + "\n")
            tool("decompress_datalist.py", "--datalist", lst, "--output_dir", d + "_dec", *flags)
        runs.append({"tag": tag, "dir": d, "acc": acc, "scenes": scenes, "method": method, "uniform": uniform,
                     "decode": decode})
        print("[run]", tag, len(src), "frames", flush=True)

    for acc in LEVELS:
        run(f"uniform_{acc}", list(frames) if acc in (.02, .04) else [first], acc)
        run(f"nonuniform_{acc}", [first], acc, uniform=False)
    if opt.data:
        run("uniform_0.02_again", [first], .02)
        run("uniform_0.02_cpu", [first], .02, "--cpu")
        for acc in FIG4_ACC:
            for m in ("deflate", "lz4"):
                run(f"uniform_{acc}_{m}", SCENES, acc, method=m, decode=acc == .02)
        for seg in ["FPS"] + ["DBSCAN"] * opt.dbscan:
            for model in ("point", "plane"):
                run(f"{seg}+{model}", SCENES, .08, seg=seg, model=model, decode=seg == "FPS")

    jobs = [(s, f, [r for r in runs if s in r["scenes"]], s == first, str(out)) for s in frames for f in frames[s]]
    # spawn: a fork after importing open3d deadlocks in its OpenMP runtime
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = [r for part in pool.map(measure, jobs) for r in part]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    def mean(tag, key, scene=first):
        v = [r["bytes"] * 8 / r["n_img"] if key == "bpp" else 96 * r["n_img"] / r["bytes"] / 8 if key == "cr"
             else r[key] * 8 / r["n_img"] if key in ("ibytes", "rbytes") else r.get(key, np.nan)
             for r in rows if r["tag"] == tag and r["scene"] == scene]
        return float(np.mean(v))

    ok = {}
    uni = [r for r in rows if r["tag"].startswith("uniform") and "n_rec" in r]
    acc_of = {r["tag"]: r["acc"] for r in runs}
    bad = [r for r in uni if r["n_rec"] != r["n_img"] or r["max_err"] > acc_of[r["tag"]] + 1e-4]
    ok["R1"] = not bad
    print(f"\nR1 range error <= accuracy and no point lost: {len(uni) - len(bad)}/{len(uni)} round trips")
    for r in bad[:10]:
        print("   ", r["tag"], r["frame"], r["n_img"], r["n_rec"], r.get("max_err"), r.get("n_over"))
    print(f"\n{first}: mean over {len(frames[first])} frame(s), ours | Fig. 5 (KITTI city)")
    if not opt.data:
        print("(another scan than those of Fig. 5: its values are shown for orientation and are not judged)")
    print(f"{'setting':18}{'bpp':>14}{'CD (m)':>18}{'F1':>16}{'D2 PSNR':>16}")
    for name, table, tol in (("uniform", FIG5_U, "R2"), ("nonuniform", FIG5_N, "S1"), ("draco", FIG5_D, "S2")):
        good = []
        for k, p in table.items():
            v = [mean(f"{name}_{k}", q) for q in ("bpp", "cd", "f1", "psnr")]
            print(f"{name + ' ' + str(k):18}{v[0]:7.2f}|{p[0]:5.2f} {v[1]:9.4f}|{p[1]:.4f} "
                  f"{v[2]:9.3f}|{p[2]:.3f}{v[3]:9.2f}|{p[3]:.2f}")
            checks = [abs(v[0] / p[0] - 1) <= .15, abs(v[1] / p[1] - 1) <= (.10 if tol == "R2" else .15)]
            if tol == "R2":
                checks += [abs(v[2] - p[2]) <= .05, abs(v[3] - p[3]) <= 1.5]
            good.append(checks)
        if opt.data:  # one frame is not a mean over the city sequences
            ok[tol] = bool(np.all(good))
            print("   ", tol, "within tolerance per column:", np.sum(good, 0).tolist(), "of", len(good))
    b, c = zip(*sorted((mean(f"uniform_{a}", "bpp"), mean(f"uniform_{a}", "cd")) for a in LEVELS))
    ratio = [mean(f"draco_{q}", "cd") / np.exp(np.interp(mean(f"draco_{q}", "bpp"), b, np.log(c))) for q in FIG5_D]
    ok["R3"] = min(ratio) > 1
    print("R3 Draco CD / uniform R-PCC CD at the same bpp:", np.round(ratio, 1).tolist())

    if opt.data:
        for acc in FIG4_ACC[::-1]:  # S3 uses the last one, 0.02
            print(f"\nFig. 4 compression ratio, accuracy {acc}, ours | paper")
            good, order = [], []
            for m in FIG4:
                v = [mean(f"uniform_{acc}" + ("" if m == "bzip2" else "_" + m), "cr", s) for s in SCENES]
                order.append(v)
                good.append([abs(a / p - 1) <= .2 for a, p in zip(v, FIG4[m])])
                print(f"{m:10}" + "".join(f"{s:>13} {a:5.1f}|{p:4.1f}" for s, a, p in zip(SCENES, v, FIG4[m])))
            print("bars within 20 %:", int(np.sum(good)), "of 12; plain compressors on the quantised points, city:",
                  {m: round(mean(f"plain_{acc}_{m}", "cr"), 1) for m in FIG4}, "| paper about 6.1, 7.6, 3.9")
            order = np.array(order)
        ordered = bool((np.diff(order, axis=0) < 0).all() and (order.argmin(1) == 3).all())
        ok["S3"] = ordered and bool(np.all(good))
        print("S3 order holds:", ordered, "; bars within 20 %:", int(np.sum(good)), "of 12")
        print("\nTable I at accuracy 0.08: IBPP / RBPP / Res, ours | paper")
        good = []
        for tag, table in TABLE1.items():
            if tag not in acc_of:
                continue
            for s, p in zip(SCENES, table):
                v = [mean(tag, k, s) for k in ("ibytes", "rbytes", "res")]
                print(f"{tag:13}{s:12}" + " / ".join(f"{a:.2f}" for a in v) + "  | " + " / ".join(map(str, p)))
                if tag.startswith("FPS"):
                    good += [abs(a / q - 1) <= .2 for a, q in zip(v[:2], p[:2])]
        lower = mean("FPS+plane", "res") < mean("FPS+point", "res")
        ok["S4"] = bool(np.all(good)) and lower
        print("S4 FPS cells within 20 %:", int(np.sum(good)), "of 16 ; plane lowers the city residual:", lower)
        for t in ("uniform_0.02", "uniform_0.02_again", "uniform_0.02_cpu"):
            print(f"{t:20} bpp {mean(t, 'bpp'):.4f}  CD {mean(t, 'cd'):.5f}")
        for s in SCENES:
            n = [(r["n_raw"], r["n_img"]) for r in rows if r["tag"] == "uniform_0.02" and r["scene"] == s]
            print(f"projection loss {s}: {100 * (1 - np.mean([b / a for a, b in n])):.1f} % of the raw points; against "
                  f"the raw cloud CD {mean('uniform_0.02', 'cd_raw', s):.4f} F1 {mean('uniform_0.02', 'f1_raw', s):.3f}")
        need = ["R1", "R2", "R3"]
    else:
        flags = ["--accuracy", .02, "--model_method", "plane", "--segment_method", "FPS"]
        one, rec = out / "one.rpcc", out / "one.pcd"
        log = tool("compress.py", "--input", frames[first][0], "--output", one, *flags)
        log += tool("decompress.py", "--input", one, "--output", rec, *flags, "--eval",
                    "--original_point_cloud", frames[first][0])
        print("\nThe tools' own report, accuracy 0.02:\n" + log[log.index("Time Cost"):])
        own = {k: float(re.findall(re.escape(k) + r"\s+([\d.e+-]+)", log)[-1])
               for k in ("BPP: ", "Chamfer Distance (mean): ")}
        ok["C1"] = (abs(own["BPP: "] / mean("uniform_0.02", "bpp") - 1) < .02
                    and abs(own["Chamfer Distance (mean): "] / mean("uniform_0.02", "cd") - 1) < .02)
        print("C1 the tools' --eval agrees with this script within 2 %:", ok["C1"])
        need = ["R1", "R3", "C1"]
    print()
    for k in sorted(ok, key=lambda k: (k not in need, k)):
        print(f"{k} {'pass' if ok[k] else 'FAIL'}{'' if k in need else ' (only reported)'}: {CRITERIA[k]}")
    passed = all(ok[k] for k in need)
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'} (needs {', '.join(need)})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
