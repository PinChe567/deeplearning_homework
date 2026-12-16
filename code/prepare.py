"""Read-only inputs. Place intermediate arrays in an external scratch directory."""
import argparse
from pathlib import Path
import hashlib
import json
import re
import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np

PATTERN = re.compile(r'stack(\d+)_\d+nm_(\d+)msec_')


def collect(root):
    groups, stills = {}, []
    for path in sorted(root.rglob("*.tif")):
        match = PATTERN.search(path.name)
        if match:
            groups.setdefault(path.parent, []).append((*map(int, match.groups()), path))
        else:
            stills.append(path.relative_to(root).as_posix())
    return groups, stills


def convert(root, cache):
    """Bin XY by four. Time and z remain separate. Reject partial volumes."""
    groups, stills = collect(root)
    print("Unsequenced:", stills, flush=True)
    cv2.setNumThreads(1)
    for index, (folder, rows) in enumerate(groups.items(), 1):
        key = f"L{index:02d}"
        seq = sorted(rows)
        meta = dict(id=key, source=folder.relative_to(root).as_posix(),
                    files=len(seq), ids=[], ms=[], invalid=[], unsequenced=stills)
        settings = next(folder.glob("*Settings.txt"), None)
        count = re.search(r"# of stacks \(0\)\s*:\s*(\d+)", settings.read_text(errors="ignore")) if settings else None
        meta['planned'] = int(count[1]) if count else None
        final = cache / (key + ".json")
        if final.exists():
            old = json.loads(final.read_text())
            if (old['files'], old['source']) == (len(rows), meta['source']):
                print(key, "reusing scratch", flush=True)
                continue
            raise ValueError("Input changed. Use a new scratch folder.")
        shape = (len(seq), 5, 256, 256)
        output = np.lib.format.open_memmap(cache / (key + ".npy"), mode="w+", dtype="float32", shape=shape)
        digest = hashlib.sha256()
        for n, ms, path in seq:
            data = np.fromfile(path, np.uint8)
            digest.update(data)
            try:
                ok, planes = cv2.imdecodemulti(data, cv2.IMREAD_UNCHANGED)
            except cv2.error:
                ok = False
            if (not ok or len(planes) != 5 or
                    any(p.shape != (1024, 1024) or p.dtype != np.uint16 for p in planes)):
                meta["invalid"].append(n)
                continue
            j = len(meta["ids"])
            for z, plane in enumerate(planes):
                output[j, z] = cv2.resize(plane.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
            meta["ids"].append(n)
            meta["ms"].append(ms)
        output.flush()
        del output
        meta["sha256"] = digest.hexdigest()
        if not meta["ids"]:
            raise RuntimeError(f"No valid volumes in {key}")
        meta["absent"] = sorted(set(range(max(n for n, _, _ in seq) + 1)) - {n for n, _, _ in seq})
        print(key, folder.name, len(meta["ids"]), meta["planned"], meta["invalid"], meta["absent"], flush=True)
        final.write_text(json.dumps(meta))


PUBLIC_FILE = "AeroSense-02a-lightsheet-analysis-and-media.zip"
PUBLIC_URL = "https://zenodo.org/records/23469212/files/" + PUBLIC_FILE + "?download=1"
MD5 = "15f09eaf0920174ef74f9bf71f510f5d"

# Recovered from the four labelled outlines of the original GH146 ROI-map
# SVGs in the same archive, in the source image's 1024 px edge coordinates.
GH = {
    "03": dict(left=[65,333,324,731], middle=[365,308,795,485],
               right=[740,139,985,305], up=[405,32,727,291]),
    "04": dict(left=[167,305,407,703], middle=[424,324,931,521],
               right=[855,73,1024,321], up=[491,36,844,307])
}


def public(cache, archive=None):
    """Use the archived frame streams underlying Videos 1–3, with physical time."""
    import zipfile
    import io
    import csv
    import urllib.request
    if archive is None:
        archive = cache / PUBLIC_FILE
        if not archive.exists():
            print("Downloading the public media archive (67 MB)...", flush=True)
            urllib.request.urlretrieve(PUBLIC_URL, archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != MD5:
        raise ValueError(f"Check download against Zenodo MD5. File: {archive}")
    with zipfile.ZipFile(archive) as zf:
        def read(end):
            names = [n for n in zf.namelist() if n.endswith(end)]
            assert len(names) == 1
            return zf.read(names[0])

        for key, run, label in [("V1", "TH", "Normalized_TH"), ("V2", "03", "MAX_03"), ("V3", "04", "MAX_04")]:
            group = "TH" if run == "TH" else "GH146"
            base = f"/videos/{group}/{label}_frames."
            data, info = read(base + "bin"), json.loads(read(base + "json"))
            assert info["frames"] == 696 == len(info["offsets"]) - 1
            assert info["offsets"][-1] == len(data)
            if group == "TH":
                boxes = {r["csv_roi"]: [r[c] for c in ["left","top","right","bottom"]]
                         for r in json.loads(read("/TH/roi-map.json"))["rectangles"]
                         if r["csv_roi"] != "background"}
            else:
                boxes = GH[run]
            out = np.lib.format.open_memmap(cache / (key + ".npy"), mode="w+",
                                            dtype="float32", shape=(696, 1, 256, 256))
            for i, (lo, hi) in enumerate(zip(info["offsets"], info["offsets"][1:])):
                mono = cv2.imdecode(np.frombuffer(data[lo:hi], dtype="u1"), cv2.IMREAD_GRAYSCALE)
                assert mono.shape == (640, 640)
                out[i, 0] = cv2.resize(mono.astype("f"), (256,256), interpolation=cv2.INTER_AREA)
            out.flush()
            del out
            times = info["acquisitionTimesSeconds"]
            # Source values are used only for agreement checks, never as training targets.
            table = read(f"/results/{group}/full_recording_dff.csv").decode("utf-8-sig")
            rows = list(csv.DictReader(io.StringIO(table)))
            ref = {}
            for roi in boxes:
                subset = [r for r in rows if r["run"] == run and r["roi"] == roi]
                np.testing.assert_allclose([float(r["time_s"]) for r in subset], times, atol=.001)
                assert [int(r["frame"]) for r in subset] == list(range(1,697))
                ref[roi] = [float(r["fluorescence_au"]) for r in subset]
            meta = dict(id=key, source=label, files=696, ids=list(range(696)),
                        ms=[round(f*1000) for f in times], planned=696, invalid=[], absent=[],
                        events=info["odorPhases"], boxes=boxes, reference=ref,
                        sha256=hashlib.sha256(data).hexdigest())
            (cache / (key + ".json")).write_text(json.dumps(meta))
            print(key, label, len(times), "decoded and timestamp-matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--local", type=Path, help="Root of the private light-sheet folders")
    parser.add_argument("--public", action="store_true", help="Decode all three Zenodo previews")
    parser.add_argument("--zip", type=Path, help="Use an existing copy of the Zenodo ZIP")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    if args.local:
        convert(args.local, args.scratch)
    if args.public or args.zip:
        public(args.scratch, args.zip)
    elif not args.local:
        parser.error("Select --local, --public or --zip.")
