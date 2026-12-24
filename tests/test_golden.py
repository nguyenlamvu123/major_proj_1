"""Golden-file test — testcase là DỮ LIỆU, file này không chứa testcase nào.

    tests/input/testcaseN/mota.txt      mô tả tiếng Việt: mục đích, đầu vào, kỳ vọng, vì sao quan trọng
    tests/input/testcaseN/params.json   {"kind", "desc", ...} — xem từng kind bên dưới
    tests/expect/testcaseN/*.json       kết quả kỳ vọng
    tests/actual/testcaseN/             sinh ra mỗi lần chạy rồi đem so với expect/ (gitignore)

kind = "label_stats" trademark_ocr.label_stats.main trên <WORK>/data/processed/split_<tập>.csv
                  dựng từ params["splits"] ({tập: [hàng]} hoặc {tập: {"rows", "repeat"}});
                  params["args"] = cờ thêm -> result.json (label_stats.json), md.json (các dòng .md)
kind = "err_summary" trademark_ocr.error_analysis.main --no-plot trên <WORK>/reports dựng từ
                  params["reports"] ({tên file: [[pred, gt], ...]} hoặc {tên file: [{cột: giá
                  trị}, ...]} khi cần thêm cột như drawing_kind; cột lấy theo hàng đầu);
                  params["args"] = cờ thêm
                  -> result.json (err_summary.json), md.json (các dòng err_summary.md)
kind = "plan"     scripts/09_full_pipeline_cpu.sh --dry-run trên một DATA_ROOT/venv dựng từ
                  params["state"]; params["args"] = cờ thêm.
                  -> plan.json (các dòng [plan], đường dẫn tạm thay bằng <DATA_ROOT>/<VENV>),
                     exit.json {"code"}, error.json {"code", "stderr_contains"} nếu kỳ vọng lỗi,
                     forbidden.json (lệnh git/curl/wget/python bị gọi — dry-run phải là []).
       state = {"stamps": {bước: [nội dung, tuổi_giây]},   -> <DATA_ROOT>/.pipeline/<bước>
                "files": {đường dẫn tương đối DATA_ROOT: tuổi_giây},
                "venv": {"python": true, "stamp": [nội dung, tuổi_giây]},
                "runs": [{"model", "ts", "ckpt_age", "done", "env": {...},
                          "files": {tên file trong run dir: nội dung}}],   vd UNDERTRAINED
                "reports": {tên file: tuổi_giây},  -> <WORK>/reports (REPORTS_DIR)
                "fake_gpu": true}   -> có nvidia-smi giả trong PATH
kind = "budget"   trademark_ocr.train_utils.epochs_for_budget(**params["inputs"]) -> result.json
kind = "eval_sh"  scripts/06_eval.sh với PYTHON giả ghi lại lệnh; params["state"] như plan
                  (runs + files + reports), params["args"] -> calls.json, exit.json,
                  forbidden.json, reports_after.json (file trong REPORTS_DIR sau khi chạy,
                  thư mục archive/<giờ> thay bằng archive/<TS>)
kind = "train_sh" scripts/05_train.sh với PYTHON giả ghi lại lệnh, DATA_ROOT=<WORK>/data dựng từ
                  params["state"]["files"] (đường dẫn có thể ra ngoài DATA_ROOT bằng "../"),
                  params["args"] -> calls.json, exit.json, forbidden.json, log.json (các dòng
                  "[05_train]", python giả thay bằng <PYTHON>), error.json nếu thoát khác 0
kind = "verdict"  trademark_ocr.train_utils.train_verdict trên một run dir có các checkpoint
                  tên params["ckpts"] (file rỗng); params["kwargs"] -> result.json
kind = "metrics"  trademark_ocr.metrics.evaluate_metrics(params["preds"], params["gts"]),
                  làm tròn 6 chữ số -> result.json
kind = "curves"   trademark_ocr.train_curves.build trên <WORK>/runs dựng từ params["runs"]:
                  [{"model", "ts", "env": {...}, "files": {tên: nội dung}, "max_epochs": N
                    (-> config/config.yaml), "events": [{"name": tên file events,
                    "steps_per_epoch": N, "epochs": [{"e": epoch 0-based, "loss": [mỗi bước],
                    "val": [val_loss, val_accuracy, val_NED]}]}]}]
                  bước của loss thứ i trong epoch e = e·N + i; val ghi ở bước e·N + N − 1 (như
                  Lightning: validate ở bước cuối epoch). params["models"], params["plot"].
                  -> result.json, files.json (file trong out-dir), md.json (các dòng train_curves.md)

kind = "wipo"     trademark_ocr.wipo_lmdb (thí nghiệm W1: dữ liệu train từ lượt cào WIPO). params["mode"]:
                  "normalize" -> normalize_label / mark_key trên params["inputs"] / ["key_inputs"];
                  "scan"      -> scan_rows trên lượt cào giả dựng từ params["rows"] + params["exclude"];
                  "order"     -> order_pools + take (khử trùng nhãn, tái lập theo seed, thiếu mẫu);
                  "rare"      -> order_pools với từng params["cases"] {rare_below, take}: nhãn có chữ hiếm đứng đầu;
                  "near_dup"  -> NearDupChecker(params["refs"]) trên params["cands"] -> result.json;
                  "build"     -> build(...) -> result.json; "dst_exists" -> error.json;
                  "subset"    -> subset_lmdb trên LMDB giả 10 mẫu -> result.json / error.json;
                  "layout"    -> make_layout + đọc lại bằng strhub build_tree_dataset;
                  "layout_err"-> các lỗi của make_layout; "cli" -> main([...]); "config" -> compose_config.
                  (W2) "build_mem"   -> build lấy hết kho dưới tracemalloc: đỉnh bộ nhớ so với tổng byte ảnh;
                  "build_twice" -> build 2 lần cùng seed + 1 lần khác seed, so từng khoá/giá trị LMDB;
                  "config_diff" -> các khoá lá khác nhau giữa params["base"] và params["config"].
       Ảnh giả: {"kind": "blocks"|"white_text"|"blank"|"noise"|"corrupt", "seed", "w", "h", "quality"}; hàng
       có "img" thì có file images/<serial>.jpg. Mỗi hàng thêm "applicant" giả để kiểm không lọt vào LMDB.

MỌI lệnh bash chạy với REPORTS_DIR=<WORK>/reports: 06_eval.sh chuyển báo cáo cũ vào archive,
để mặc định thì test sẽ dọn reports/ THẬT của repo (đã xảy ra một lần khi viết tính năng này).

Thêm testcase = thêm thư mục, không sửa file này. Chạy:
    python -m pytest -q tests/test_golden.py
    python -m unittest tests.test_golden -v
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPO = BASE.parent
sys.path.insert(0, str(REPO / "src"))

INPUT, EXPECT, ACTUAL = BASE / "input", BASE / "expect", BASE / "actual"

#: lệnh mà testcase bash KHÔNG được gọi tới (mạng hoặc chạy thật); stub ghi lại rồi thoát 97
FORBIDDEN = ("git", "curl", "wget", "python", "python3", "pip", "systemd-inhibit")


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def touch_age(path: Path, age: float, content: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    t = time.time() - age
    os.utime(path, (t, t))


def make_stubs(out: Path, state: dict) -> Path:
    """Thư mục bin/ đứng đầu PATH: stub cho lệnh cấm + nvidia-smi giả (nếu state cần)."""
    bin_dir = out / "bin"
    bin_dir.mkdir(parents=True)
    log = out / "forbidden.txt"
    for name in FORBIDDEN:
        stub = bin_dir / name
        stub.write_text(f'#!/bin/sh\necho "{name} $*" >> "{log}"\nexit 97\n', encoding="utf-8")
        stub.chmod(0o755)
    if state.get("fake_gpu"):
        gpu = bin_dir / "nvidia-smi"
        gpu.write_text("#!/bin/sh\necho 'GPU 0: fake'\n", encoding="utf-8")
        gpu.chmod(0o755)
    return bin_dir


def build_state(state: dict, data_root: Path, venv: Path) -> None:
    for step, (content, age) in state.get("stamps", {}).items():
        touch_age(data_root / ".pipeline" / step, age, content + "\n")
    for rel, age in state.get("files", {}).items():
        touch_age(data_root / rel, age, "x")
    if "venv" in state:
        if state["venv"].get("python"):
            touch_age(venv / "bin" / "python", 0, "#!/bin/sh\n")
            (venv / "bin" / "python").chmod(0o755)
        if "stamp" in state["venv"]:
            content, age = state["venv"]["stamp"]
            touch_age(venv / ".pipeline_setup", age, content + "\n")
    for run in state.get("runs", []):
        rd = data_root / "runs" / run["model"] / run["ts"]
        rd.mkdir(parents=True, exist_ok=True)       # run dir có thể rỗng (hydra tạo, chưa có ckpt)
        if run.get("ckpt_age") is not None:
            touch_age(rd / "checkpoints" / "last.ckpt", run["ckpt_age"], "ckpt")
        if run.get("done"):
            touch_age(rd / "DONE", 0)
        if run.get("env"):
            touch_age(rd / "pipeline_train.env", 0,
                      "".join(f"{k}={v}\n" for k, v in run["env"].items()))
        for name, content in run.get("files", {}).items():
            touch_age(rd / name, 0, content)
    for name, age in state.get("reports", {}).items():
        touch_age(data_root.parent / "reports" / name, age, "x")


def normalize(text: str, mapping: dict[str, str]) -> str:
    for real, placeholder in mapping.items():
        text = text.replace(real, placeholder)
    return text


def run_bash(script: str, args: list[str], *, out: Path, state: dict, extra_env: dict) -> tuple:
    work = out / "work"
    data_root, venv = work / "data", work / "venv"
    build_state(state, data_root, venv)
    bin_dir = make_stubs(out, state)
    env = {k: v for k, v in os.environ.items() if k not in ("DATA_ROOT", "PYTHON")}
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '/usr/bin:/bin')}"
    env["REPORTS_DIR"] = str(work / "reports")
    env.update({k: v.replace("<WORK>", str(work)) for k, v in extra_env.items()})
    args = [a.replace("<WORK>", str(work)) for a in args]
    proc = subprocess.run(["bash", str(REPO / "scripts" / script), *args], env=env,
                          capture_output=True, text=True, timeout=60)
    mapping = {str(data_root): "<DATA_ROOT>", str(venv): "<VENV>", str(work): "<WORK>",
               str(REPO): "<REPO>"}
    forbidden_log = out / "forbidden.txt"
    forbidden = forbidden_log.read_text(encoding="utf-8").splitlines() if forbidden_log.exists() else []
    return proc, mapping, [normalize(f, mapping) for f in forbidden], data_root, venv


def run_case(name: str) -> Path:
    inp, out = INPUT / name, ACTUAL / name
    params = json.loads((inp / "params.json").read_text(encoding="utf-8"))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    kind = params["kind"]

    if kind == "budget":
        from trademark_ocr.train_utils import epochs_for_budget
        dump(out / "result.json", epochs_for_budget(**params["inputs"]))

    elif kind == "label_stats":
        import csv
        from trademark_ocr.label_stats import main as stats_main
        work = out / "work"
        proc_dir = work / "data" / "processed"
        proc_dir.mkdir(parents=True)
        for subset, spec in params["splits"].items():
            rows = spec if isinstance(spec, list) else spec["rows"] * spec.get("repeat", 1)
            cols = sorted({k for r in rows for k in r}) or ["word_mark"]
            with (proc_dir / f"split_{subset}.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
        md = work / "out" / "label_stats.md"
        stats_main(["--data-root", str(work / "data"), "--out", str(md), *params.get("args", [])])
        dump(out / "result.json", json.loads(md.with_suffix(".json").read_text(encoding="utf-8")))
        dump(out / "md.json", md.read_text(encoding="utf-8").splitlines())

    elif kind == "err_summary":
        import csv
        from trademark_ocr.error_analysis import main as err_main
        work = out / "work"
        rdir, odir = work / "reports", work / "figures"
        rdir.mkdir(parents=True)
        for name, rows in params["reports"].items():
            with (rdir / name).open("w", encoding="utf-8", newline="") as fh:
                if rows and isinstance(rows[0], dict):
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                else:
                    w = csv.writer(fh)
                    w.writerow(["pred", "gt"])
                    w.writerows(rows)
        err_main(["--reports", str(rdir), "--out-dir", str(odir), "--no-plot",
                  *params.get("args", [])])
        res = json.loads((odir / "err_summary.json").read_text(encoding="utf-8"))
        res["reports"] = [Path(p).name for p in res["reports"]]
        dump(out / "result.json", res)
        dump(out / "md.json", (odir / "err_summary.md").read_text(encoding="utf-8").splitlines())

    elif kind == "plan":
        proc, mapping, forbidden, data_root, venv = run_bash(
            "09_full_pipeline_cpu.sh",
            ["--dry-run", "--data-root", "<WORK>/data", "--venv", "<WORK>/venv", *params.get("args", [])],
            out=out, state=params.get("state", {}), extra_env={})
        lines = [normalize(l, mapping) for l in proc.stdout.splitlines() if l.startswith("[plan]")]
        dump(out / "plan.json", lines)
        dump(out / "exit.json", {"code": proc.returncode})
        dump(out / "forbidden.json", forbidden)
        if proc.returncode != 0:
            dump(out / "error.json", {"code": proc.returncode, "stderr": normalize(proc.stderr, mapping)})
        # dry-run không được tạo gì trong DATA_ROOT ngoài trạng thái testcase tự dựng
        work = data_root.parent
        created = sorted(str(p.relative_to(work)) for p in work.rglob("*") if p.is_file()) \
            if work.exists() else []
        dump(out / "files_after.json", created)

    elif kind == "eval_sh":
        calls = out / "python_calls.txt"
        fake_py = out / "fake_python"
        fake_py.write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\n', encoding="utf-8")
        fake_py.chmod(0o755)
        proc, mapping, forbidden, *_ = run_bash(
            "06_eval.sh", params.get("args", []), out=out, state=params.get("state", {}),
            extra_env={"DATA_ROOT": "<WORK>/data", "PYTHON": str(fake_py)})
        lines = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
        dump(out / "calls.json", [normalize(l, mapping) for l in lines])
        dump(out / "exit.json", {"code": proc.returncode})
        dump(out / "forbidden.json", forbidden)
        skipped = [normalize(l, mapping) for l in proc.stdout.splitlines() if "bỏ qua" in l]
        dump(out / "skipped.json", skipped)
        reports = out / "work" / "reports"
        after = sorted(re.sub(r"archive/\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d", "archive/<TS>",
                              str(f.relative_to(reports)))
                       for f in reports.rglob("*") if f.is_file()) if reports.exists() else []
        dump(out / "reports_after.json", after)
        if proc.returncode != 0:
            dump(out / "error.json", {"code": proc.returncode,
                                      "stderr": normalize(proc.stderr, mapping)})
    elif kind == "train_sh":
        calls = out / "python_calls.txt"
        fake_py = out / "fake_python"
        fake_py.write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\n', encoding="utf-8")
        fake_py.chmod(0o755)
        proc, mapping, forbidden, *_ = run_bash(
            "05_train.sh", params.get("args", []), out=out, state=params.get("state", {}),
            extra_env={"DATA_ROOT": "<WORK>/data", "PYTHON": str(fake_py)})
        # python giả nằm dưới tests/actual/ (trong <REPO>) -> thay TRƯỚC khi thay <REPO>
        mapping = {str(fake_py): "<PYTHON>", **mapping}
        lines = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
        dump(out / "calls.json", [normalize(l, mapping) for l in lines])
        dump(out / "exit.json", {"code": proc.returncode})
        dump(out / "forbidden.json", forbidden)
        dump(out / "log.json", [normalize(l, mapping) for l in proc.stdout.splitlines()
                                if l.startswith("[05_train]")])
        if proc.returncode != 0:
            dump(out / "error.json", {"code": proc.returncode,
                                      "stderr": normalize(proc.stderr, mapping)})

    elif kind == "verdict":
        from trademark_ocr.train_utils import train_verdict
        run_dir = out / "work" / "run"
        (run_dir / "checkpoints").mkdir(parents=True)
        for ck in params["ckpts"]:
            (run_dir / "checkpoints" / ck).write_bytes(b"")
        dump(out / "result.json", train_verdict(run_dir, **params.get("kwargs", {})))

    elif kind == "metrics":
        from trademark_ocr.metrics import evaluate_metrics
        res = evaluate_metrics(params["preds"], params["gts"])
        dump(out / "result.json", {k: round(v, 6) for k, v in res.items()})

    elif kind == "curves":
        from trademark_ocr.train_curves import build
        runs_root = out / "work" / "runs"
        for run in params["runs"]:
            rd = runs_root / run["model"] / run["ts"]
            rd.mkdir(parents=True, exist_ok=True)
            if run.get("env"):
                (rd / "pipeline_train.env").write_text(
                    "".join(f"{k}={v}\n" for k, v in run["env"].items()), encoding="utf-8")
            for fname, content in run.get("files", {}).items():
                (rd / fname).parent.mkdir(parents=True, exist_ok=True)
                (rd / fname).write_text(content, encoding="utf-8")
            if run.get("max_epochs") is not None:
                (rd / "config").mkdir(exist_ok=True)
                (rd / "config" / "config.yaml").write_text(
                    f"trainer:\n  max_epochs: {run['max_epochs']}\n", encoding="utf-8")
            for ev in run.get("events", []):
                write_events(rd, ev)
        out_dir = out / "work" / "figures"
        res = build(runs_root, out_dir, params.get("models"), plot=params.get("plot", False))
        dump(out / "result.json", res)
        dump(out / "files.json", sorted(p.name for p in out_dir.iterdir()))
        dump(out / "md.json", (out_dir / "train_curves.md").read_text(encoding="utf-8").splitlines())

    elif kind == "wipo":
        run_wipo(params, out)

    else:
        raise ValueError(f"{name}: kind lạ {kind!r}")
    return out


#: chủ đơn giả ghi vào rows.jsonl của lượt cào giả: không được xuất hiện trong LMDB sinh ra
_FAKE_APPLICANT = "NGUYỄN VĂN GIẢ"


def _wipo_image(spec: dict) -> bytes:
    """Ảnh giả tất định theo ``spec`` (xem docstring kind "wipo")."""
    import io
    import numpy as np
    from PIL import Image, ImageDraw

    kind = spec.get("kind", "blocks")
    w, h, q = spec.get("w", 128), spec.get("h", 64), spec.get("quality", 95)
    if kind == "corrupt":
        return b"khong phai anh"
    if kind == "blocks":
        grid = np.random.RandomState(spec["seed"]).randint(0, 256, (4, 8)).astype("uint8")
        im = Image.fromarray(grid, "L").resize((w, h), Image.NEAREST).convert("RGB")
    elif kind == "white_text":
        # nền trắng + một khối đen nhỏ (giả dòng chữ); seed đổi vị trí khối
        im = Image.new("RGB", (w, h), "white")
        x0 = 8 + 28 * (spec["seed"] % 4)
        ImageDraw.Draw(im).rectangle([x0, 25, x0 + 30, 39], fill="black")
    elif kind == "blank":
        im = Image.new("RGB", (w, h), "white")
    elif kind == "noise":
        # nhiễu màu gần như không nén được: file JPEG lớn, để đo bộ nhớ khi build (testcase223)
        im = Image.fromarray(np.random.RandomState(spec["seed"]).randint(0, 256, (h, w, 3)).astype("uint8"), "RGB")
    else:
        raise ValueError(f"ảnh giả: kind lạ {kind!r}")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return buf.getvalue()


def _wipo_run(work: Path, rows: list[dict]) -> Path:
    """Thư mục lượt cào giả: rows.jsonl + images/<serial>.jpg (chỉ hàng có "img")."""
    run = work / "run"
    (run / "images").mkdir(parents=True)
    with (run / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            rec = {"serial_number": r["serial_number"], "word_mark": r.get("word_mark"),
                   "applicant": _FAKE_APPLICANT, "filing_date": "01.01.2020"}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if "img" in r:
                (run / "images" / f"{r['serial_number']}.jpg").write_bytes(_wipo_image(r["img"]))
    return run


def _wipo_exclude_csv(work: Path, rows: list[dict]) -> Path:
    import csv
    path = work / "exclude.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["serial_number", "word_mark", "applicant"])
        w.writeheader()
        for r in rows:
            w.writerow({"serial_number": r["serial_number"], "word_mark": r["word_mark"],
                        "applicant": _FAKE_APPLICANT})
    return path


def _wipo_lmdb(path: Path, images: list[bytes], labels: list[str] | None = None,
               metas: list[dict] | None = None) -> None:
    import lmdb
    path.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(path), map_size=1 << 24)
    with env.begin(write=True) as txn:
        for i, img in enumerate(images, 1):
            txn.put(f"image-{i:09d}".encode(), img)
            txn.put(f"label-{i:09d}".encode(), (labels[i - 1] if labels else "REF").encode())
            if metas:
                txn.put(f"meta-{i:09d}".encode(), json.dumps(metas[i - 1]).encode())
        txn.put(b"num-samples", str(len(images)).encode())
    env.close()


def _wipo_read_lmdb(path: Path) -> tuple[list[dict], bytes]:
    import lmdb
    env = lmdb.open(str(path), readonly=True, lock=False)
    rows = []
    with env.begin() as txn:
        n = int(txn.get(b"num-samples"))
        for i in range(1, n + 1):
            meta = txn.get(f"meta-{i:09d}".encode())
            rows.append({"image": txn.get(f"image-{i:09d}".encode()),
                         "label": txn.get(f"label-{i:09d}".encode()).decode("utf-8"),
                         "meta": json.loads(meta) if meta else None})
        all_values = b"".join(v for _, v in txn.cursor())
    env.close()
    return rows, all_values


def run_wipo(params: dict, out: Path) -> None:
    import contextlib
    import io
    from trademark_ocr import wipo_lmdb as wl

    mode = params["mode"]
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    if mode == "normalize":
        dump(out / "result.json", {"labels": [wl.normalize_label(s) for s in params["inputs"]],
                                   "keys": [wl.mark_key(s) for s in params["key_inputs"]]})
    elif mode == "scan":
        run = _wipo_run(work, params["rows"])
        excl = params.get("exclude", [])
        cands, counts = wl.scan_rows(run / "rows.jsonl", run / "images",
                                     exclude_serials={r["serial_number"] for r in excl},
                                     exclude_keys={wl.mark_key(r["word_mark"]) for r in excl})
        dump(out / "result.json", {"counts": counts, "kept": [[c.serial, c.label] for c in cands]})
    elif mode in ("order", "rare"):
        run = _wipo_run(work, params["rows"])
        cands, _ = wl.scan_rows(run / "rows.jsonl", run / "images", exclude_serials=set(), exclude_keys=set())
        if mode == "order":
            a = wl.order_pools(cands, seed=params["seed"], rare_below=0)
            b = wl.order_pools(cands, seed=params["seed"], rare_below=0)
            c = wl.order_pools(cands, seed=params["other_seed"], rare_below=0)
            sig = lambda p: ([x.serial for x in p.vn], [x.serial for x in p.plain])
            dump(out / "result.json", {
                "n_cands": len(cands), "deduped_away": a.deduped_away,
                "pool_vn": len(a.vn), "pool_plain": len(a.plain),
                "vn_labels": sorted(x.label for x in a.vn),
                "plain_keys": sorted(wl.mark_key(x.label) for x in a.plain),
                "same_seed_equal": sig(a) == sig(b), "diff_seed_differs": sig(a) != sig(c),
                "take_vn": len(wl.take(a.vn, params["take_vn"])[0]),
                "take_plain": len(wl.take(a.plain, params["take_plain"])[0])})
        else:
            res = {}
            for case in params["cases"]:
                p = wl.order_pools(cands, seed=params["seed"], rare_below=case["rare_below"])
                taken, _ = wl.take(p.vn, case["take"])
                res[f"rare_below={case['rare_below']}"] = {"rare": p.rare, "taken": sorted(x.label for x in taken)}
            dump(out / "result.json", res)
    elif mode == "near_dup":
        checker = wl.NearDupChecker([_wipo_image(s) for s in params["refs"]], min_corr=params.get("min_corr", 0.95))
        dump(out / "result.json", [checker(_wipo_image(s)) for s in params["cands"]])
    elif mode in ("build", "dst_exists"):
        run = _wipo_run(work, params["rows"])
        excl = _wipo_exclude_csv(work, params.get("exclude", []))
        ref = work / "ref"
        _wipo_lmdb(ref, [_wipo_image(s) for s in params.get("refs", [])])
        dst = work / "w1"
        if mode == "dst_exists":
            _wipo_lmdb(dst, [_wipo_image({"seed": 1})])
        try:
            wl.build(run, dst, exclude_csv=excl, ref_lmdbs=[ref], n_vn=params["n_vn"],
                     n_plain=params["n_plain"], seed=params["seed"], rare_below=params.get("rare_below", 0))
        except wl.WipoError as exc:
            dump(out / "error.json", {"code": 1, "stderr": str(exc)})
            return
        from strhub.data.dataset import build_tree_dataset
        from trademark_ocr.charset import CHARSET_VI
        rows, values = _wipo_read_lmdb(dst)
        src = {r["serial_number"]: r for r in params["rows"]}
        stats = json.loads((dst / "stats.json").read_text(encoding="utf-8"))
        vn = [r["label"] for r in rows if any(not ch.isascii() and ch.isalpha() for ch in r["label"])]
        n_vn_letters = sum(1 for r in rows for ch in r["label"] if not ch.isascii() and ch.isalpha())
        dump(out / "result.json", {
            "num_samples": len(rows),
            "labels_upper": all(r["label"] == r["label"].upper() for r in rows),
            "vn_labels_ok": len(vn) == params["expect_n_vn"] and set(vn) <= set(params["vn_pool"]),
            "plain_labels": sorted(r["label"] for r in rows if r["label"] not in vn),
            "images_identical": all(r["image"] == _wipo_image(src[r["meta"]["serial_number"]]["img"]) for r in rows),
            "meta_ok": all(set(r["meta"]) == {"source", "serial_number"} and r["meta"]["source"] == "wipo" for r in rows),
            "no_applicant": _FAKE_APPLICANT.encode() not in values,
            "strhub_len": len(build_tree_dataset(str(dst), CHARSET_VI, 25, 0, False, False)),
            "stats": {k: stats[k] for k in ("n", "n_vn", "n_plain", "rejected", "pool_vn", "pool_plain")},
            "stats_scan_excluded_serial": stats["scan"]["excluded_serial"],
            "stats_letters_sum_ok": sum(stats["vn_letter_counts"].values()) == n_vn_letters})
    elif mode == "subset":
        n_src = 10
        src = work / "src"
        _wipo_lmdb(src, [_wipo_image({"seed": 100 + i}) for i in range(n_src)],
                   [f"L{i:02d}" for i in range(1, n_src + 1)],
                   [{"serial_number": f"S{i:02d}"} for i in range(1, n_src + 1)])
        try:
            summary = wl.subset_lmdb(src, work / "a", n=params["n"], seed=params["seed"])
        except wl.WipoError as exc:
            dump(out / "error.json", {"code": 1, "stderr": str(exc)})
            return
        wl.subset_lmdb(src, work / "b", n=params["n"], seed=params["seed"])
        wl.subset_lmdb(src, work / "c", n=params["n"], seed=params["other_seed"])
        src_rows = {r["label"]: r for r in _wipo_read_lmdb(src)[0]}
        a, b, c = (_wipo_read_lmdb(work / k)[0] for k in "abc")
        dump(out / "result.json", {
            "summary": summary, "num_samples": len(a),
            "all_from_src": all(r["image"] == src_rows[r["label"]]["image"] and r["meta"] == src_rows[r["label"]]["meta"] for r in a),
            "distinct": len({r["label"] for r in a}) == len(a),
            "same_seed_equal": [r["label"] for r in a] == [r["label"] for r in b],
            "diff_seed_differs": {r["label"] for r in a} != {r["label"] for r in c}})
    elif mode in ("layout", "layout_err"):
        from strhub.data.dataset import build_tree_dataset
        from trademark_ocr.charset import CHARSET_VI
        src = {k: work / "src" / k for k in ("wipo", "us", "val_us", "val_vn")}
        for k, p in src.items():
            _wipo_lmdb(p, [_wipo_image({"seed": 1})] * params["sizes"][k])
        root = work / "w1"
        if mode == "layout":
            wl.make_layout(root, **src)
            train = build_tree_dataset(str(root / "lmdb" / "train" / "mix"), CHARSET_VI, 25, 0, False, False)
            val = build_tree_dataset(str(root / "lmdb" / "val"), CHARSET_VI, 25, 0, False, False)
            links = [root / "lmdb" / "train" / "mix" / "wipo", root / "lmdb" / "train" / "mix" / "us",
                     root / "lmdb" / "val" / "us", root / "lmdb" / "val" / "vn"]
            dump(out / "result.json", {
                "train_datasets": len(train.datasets), "train_total": len(train),
                "val_datasets": len(val.datasets), "val_total": len(val),
                "links_absolute": all(l.is_symlink() and Path(os.readlink(l)).is_absolute() for l in links)})
        else:
            res = {}
            bad = dict(src, val_vn=work / "khong_co")
            try:
                wl.make_layout(work / "w1_missing", **bad)
                res["missing_lmdb_err"] = False
            except wl.WipoError as exc:
                res["missing_lmdb_err"] = "không thấy LMDB" in str(exc)
            res["missing_left_nothing"] = not (work / "w1_missing" / "lmdb").exists()
            (root / "lmdb").mkdir(parents=True)
            try:
                wl.make_layout(root, **src)
                res["root_exists_err"] = False
            except wl.WipoError as exc:
                res["root_exists_err"] = "đã có" in str(exc)
            dump(out / "result.json", res)
    elif mode == "cli":
        run = _wipo_run(work, params["rows"])
        excl = _wipo_exclude_csv(work, [])
        ref = work / "ref"
        _wipo_lmdb(ref, [_wipo_image({"kind": "blank"})])
        build_argv = ["build", "--run", str(run), "--out", str(work / "w1"), "--exclude-csv", str(excl),
                      "--ref-lmdb", str(ref), "--n-vn", "5", "--n-plain", "5", "--seed", "1", "--rare-below", "0"]
        res = {}
        for tag, argv in (("build1", build_argv), ("build2", build_argv),
                          ("subset", ["subset", "--src", str(work / "w1"), "--dst", str(work / "w1s"), "--n", "1", "--seed", "1"]),
                          ("layout", ["layout", "--root", str(work / "lay"), "--wipo", str(work / "w1"), "--us", str(work / "w1s"),
                                      "--val-us", str(ref), "--val-vn", str(ref)])):
            so, se = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
                code = wl.main(argv)
            res[f"{tag}_code"] = code
            if code == 0:
                last = json.loads(so.getvalue().strip().splitlines()[-1])
                res[f"{tag}_out"] = {k: last[k] for k in ("n", "links") if k in last}
            else:
                res[f"{tag}_err_ok"] = "đã có LMDB" in se.getvalue()
        dump(out / "result.json", res)
    elif mode == "config":
        from trademark_ocr.train_utils import compose_config
        cfg = compose_config("tm_parseq_ft_wipo", [])
        m = cfg.model
        dump(out / "result.json", {
            "name": m.name, "target": m.target,
            "init_from_tail": "/".join(Path(str(m.init_from)).parts[-5:]),
            "lr": float(m.lr), "batch_size": int(m.batch_size), "img_size": list(m.img_size),
            "max_label_length": int(m.max_label_length), "charset_len": len(m.charset_train),
            "root_dir_tail": "/".join(Path(str(cfg.data.root_dir)).parts[-2:]),
            "train_dir": cfg.data.train_dir, "normalize_unicode": bool(cfg.data.normalize_unicode),
            "remove_whitespace": bool(cfg.data.remove_whitespace), "num_workers": int(cfg.data.num_workers),
            "max_epochs": int(cfg.trainer.max_epochs), "accelerator": cfg.trainer.accelerator})
    elif mode == "build_mem":
        import tracemalloc
        rows = [{"serial_number": f"45{i:08d}", "word_mark": f"mẫu số {i}" if i % 2 else f"mau so {i}",
                 "img": dict(params["img"], seed=1000 + i)} for i in range(params["n_rows"])]
        run = _wipo_run(work, rows)
        excl = _wipo_exclude_csv(work, [])
        ref = work / "ref"
        _wipo_lmdb(ref, [_wipo_image({"kind": "blank"})])
        total = sum(f.stat().st_size for f in (run / "images").iterdir())
        tracemalloc.start()
        try:
            stats = wl.build(run, work / "w2", exclude_csv=excl, ref_lmdbs=[ref], n_vn=10 ** 9, n_plain=10 ** 9,
                             seed=params["seed"], rare_below=0)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        dump(out / "result.json", {"n": stats["n"], "total_mb_ge_3": total >= 3 * 2 ** 20,
                                   "peak_lt_half_total": peak < total / 2})
    elif mode == "build_twice":
        import lmdb
        run = _wipo_run(work, params["rows"])
        excl = _wipo_exclude_csv(work, [])
        ref = work / "ref"
        _wipo_lmdb(ref, [_wipo_image({"kind": "blank"})])

        def one(tag: str, seed: int):
            dst = work / tag
            wl.build(run, dst, exclude_csv=excl, ref_lmdbs=[ref], n_vn=10 ** 9, n_plain=10 ** 9, seed=seed, rare_below=0)
            env = lmdb.open(str(dst), readonly=True, lock=False)
            with env.begin() as txn:
                kv = list(txn.cursor())
            env.close()
            return kv, json.loads((dst / "stats.json").read_text(encoding="utf-8"))

        (a, sa), (b, sb), (c, _) = one("a", params["seed"]), one("b", params["seed"]), one("c", params["other_seed"])
        dump(out / "result.json", {"num_samples": int(dict(a)[b"num-samples"]), "same_seed_identical": a == b,
                                   "stats_equal": sa == sb, "diff_seed_differs": a != c})
    elif mode == "config_diff":
        from omegaconf import OmegaConf
        from trademark_ocr.train_utils import compose_config

        def flat(cfg) -> dict:
            res: dict = {}

            def walk(x, pre: str) -> None:
                if isinstance(x, dict):
                    for k, v in x.items():
                        walk(v, f"{pre}{k}.")
                else:
                    res[pre[:-1]] = x
            walk(OmegaConf.to_container(cfg, resolve=True), "")
            return res
        a, b = flat(compose_config(params["base"])), flat(compose_config(params["config"]))
        keys = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
        # root_dir tuyệt đối phụ thuộc máy: chỉ so 2 phần cuối
        dump(out / "result.json", {"diff_keys": keys, "values": {
            k: "/".join(Path(str(b.get(k))).parts[-2:]) if k == "data.root_dir" else b.get(k) for k in keys}})
    else:
        raise ValueError(f"wipo: mode lạ {mode!r}")


def write_events(run_dir: Path, ev: dict) -> None:
    """Một file events TensorBoard đúng tên ``ev["name"]`` (thứ tự file theo tên quyết định
    run nào "train tiếp" sau), cùng bố cục bước như parseq/Lightning ghi thật."""
    import tempfile
    from torch.utils.tensorboard import SummaryWriter

    n = ev["steps_per_epoch"]
    with tempfile.TemporaryDirectory(dir=run_dir) as tmp:
        w = SummaryWriter(log_dir=tmp)
        for row in ev["epochs"]:
            e = row["e"]
            for i, loss in enumerate(row.get("loss", [])):
                w.add_scalar("loss", loss, e * n + i)
                w.add_scalar("epoch", e, e * n + i)
            if row.get("val"):
                step = e * n + n - 1
                for tag, v in zip(("val_loss", "val_accuracy", "val_NED"), row["val"]):
                    w.add_scalar(tag, v, step)
                w.add_scalar("epoch", e, step)
        w.close()
        (written,) = Path(tmp).glob("events.out.tfevents.*")
        written.rename(run_dir / ev["name"])


def compare(tc: unittest.TestCase, name: str, exp: Path, act: Path) -> None:
    files = sorted(p for p in exp.rglob("*") if p.is_file())
    # Thiếu expect/ thì vòng so không chạy lần nào và testcase xanh mà không kiểm gì.
    tc.assertTrue(files, f"{name}: expect/ rỗng hoặc không có — testcase không kiểm gì")
    if not (exp / "error.json").exists() and (act / "error.json").exists():
        err = json.loads((act / "error.json").read_text(encoding="utf-8"))
        tc.fail(f"{name}: không kỳ vọng lỗi nhưng exit {err['code']}: {err['stderr'][-500:]}")
    for exp_file in files:
        rel = exp_file.relative_to(exp)
        act_file = act / rel
        tc.assertTrue(act_file.exists(), f"{name}: actual/ thiếu {rel}")
        want = json.loads(exp_file.read_text(encoding="utf-8"))
        got = json.loads(act_file.read_text(encoding="utf-8"))
        if rel.name == "error.json":
            tc.assertEqual(want["code"], got["code"], f"{name}: sai mã thoát")
            tc.assertIn(want["stderr_contains"], got["stderr"], f"{name}: stderr thiếu thông báo")
        else:
            tc.assertEqual(want, got, f"{name}: {rel} khác expect")


class TestGolden(unittest.TestCase):
    maxDiff = None


def make_test(name: str):
    def test(self):
        compare(self, name, EXPECT / name, run_case(name))
    desc = json.loads((INPUT / name / "params.json").read_text(encoding="utf-8")).get("desc", "")
    test.__doc__ = f"{name}: {desc}"
    return test


def natural_key(path: Path) -> int:
    return int(re.search(r"\d+", path.name).group())


if not INPUT.is_dir():
    raise RuntimeError(f"không thấy thư mục testcase: {INPUT}")

for _dir in sorted(INPUT.glob("testcase*"), key=natural_key):
    setattr(TestGolden, f"test_{_dir.name}", make_test(_dir.name))


if __name__ == "__main__":
    unittest.main(verbosity=2)
