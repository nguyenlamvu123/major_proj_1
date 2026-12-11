"""Golden-file test — testcase là DỮ LIỆU, file này không chứa testcase nào.

    tests/input/testcaseN/mota.txt      mô tả tiếng Việt: mục đích, đầu vào, kỳ vọng, vì sao quan trọng
    tests/input/testcaseN/params.json   {"kind", "desc", ...} — xem từng kind bên dưới
    tests/expect/testcaseN/*.json       kết quả kỳ vọng
    tests/actual/testcaseN/             sinh ra mỗi lần chạy rồi đem so với expect/ (gitignore)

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
kind = "vn_write" fetch_vn.write_outputs(params["rows"], pool=params["pool"]) trên <WORK>/data có
                  sẵn params["existing"] ({đường dẫn: nội dung}) -> after.json (mọi file dưới
                  <WORK>/data và nội dung, đường dẫn tuyệt đối thay bằng <DATA_ROOT>);
                  params["cli"] -> cli.json (limit, pool, max_pages sau khi parse)
kind = "ft_prepare" finetune_vn prepare: <WORK>/lmdb_vn/<tập> dựng từ params["src"] ({"train/vn":
                  [mẫu], "val/vn": [mẫu]}, thiếu khoá = không có nguồn; mẫu = nhãn hoặc [nhãn,
                  meta]); params["us_src"] = [mẫu] -> LMDB US ở <WORK>/lmdb_us; params["out_files"]
                  = file có sẵn ở đích, params["out_symlink"] = đích train/vn/data.mdb là symlink tới
                  nguồn; params["args"] (có thể chứa <WORK>) -> result.json, layout.json, tree.json
                  (đích: nhãn đọc lại hoặc "symlink"), samples.json (đích: [nhãn, ảnh, meta] từng
                  mẫu, để thấy ảnh và meta đi cùng nhãn), src.json (nhãn nguồn đọc lại sau khi
                  chạy), error.json
kind = "pick_ckpt" finetune_vn pick-ckpt trên run có checkpoints/ tên params["ckpts"] (file rỗng)
                  -> stdout.json, pick.json, error.json
kind = "ft_sh"    scripts/12_finetune_vn.sh với python giả: train.py ghi lệnh rồi tạo
                  params["train"]["ckpts"] trong hydra.run.dir (thoát params["train"]["rc"]);
                  evaluate chỉ ghi lệnh; các -m trademark_ocr.* khác chạy thật. params["state"]
                  như plan (DATA_ROOT=<WORK>/data; giai đoạn 1 ở runs/parseq_ft hoặc runs/crnn,
                  run nhánh C mới ở runs/parseq_ft_vn_c hoặc runs/crnn_ft_vn), params["vn"] = nhãn LMDB
                  <WORK>/data/lmdb_vn/{train,val}/vn, params["tests"] = tập test có ở
                  <WORK>/data/lmdb/test, params["us_train"] = [mẫu] -> LMDB US ở
                  <WORK>/<params["us_train_dir"]> (mặc định data/lmdb/train/trademark),
                  params["args"] -> calls.json, exit.json, log.json (dòng "[12]"), run_files.json,
                  pick.json, ft_data.json (nhãn trong mọi <DATA_ROOT>/lmdb_ft_vn*), error.json,
                  forbidden.json. Run nhánh C nằm ở runs/<parseq_ft_vn_c|crnn_ft_vn><hậu tố>
kind = "vn_split" vn_train split trên <WORK>/data/raw/vn_pool.csv (params["pool"]) và
                  processed/split_test_vn.csv (params["test"]); params["images"] = ảnh tạo sẵn;
                  params["args"] -> train.json, val.json ([serial, nhãn]), report.json, error.json
kind = "vn_layout" vn_train layout trên <WORK>/data có sẵn params["files"] (file thật) và
                  params["links"] ({đường dẫn: đích symlink}); params["args"] -> tree.json (mỗi
                  file dưới lmdb_vn: "file" hoặc "-> đích"), error.json
kind = "config_diff" các khoá khác nhau giữa configs/hydra/<params["a"]>.yaml và <params["b"]>.yaml
                  (khoá phẳng a.b.c) -> diff.json {khoá: [giá trị a, giá trị b]}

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

    elif kind == "vn_write":
        from trademark_ocr.fetch_vn import build_parser as vn_parser
        from trademark_ocr.fetch_vn import write_outputs
        data_root = out / "work" / "data"
        for rel, content in params.get("existing", {}).items():
            touch_age(data_root / rel, 0, content)
        data_root.mkdir(parents=True, exist_ok=True)
        write_outputs(params["rows"], data_root=data_root, pool=params["pool"])
        dump(out / "after.json", tree_text(data_root, {str(data_root): "<DATA_ROOT>"}))
        if "cli" in params:
            a = vn_parser().parse_args(params["cli"])
            dump(out / "cli.json", {"limit": a.limit, "pool": a.pool, "max_pages": a.max_pages})

    elif kind == "ft_prepare":
        run_ft_prepare(params, out)

    elif kind == "pick_ckpt":
        import contextlib
        import io
        from trademark_ocr.finetune_vn import main as ft_main
        run_dir = out / "work" / "run"
        (run_dir / "checkpoints").mkdir(parents=True)
        for ck in params["ckpts"]:
            (run_dir / "checkpoints" / ck).write_bytes(b"")
        mapping = {str(out / "work"): "<WORK>"}
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                ft_main(["pick-ckpt", str(run_dir), "--json-out", str(out / "work" / "pick.json")])
        except SystemExit as e:
            dump(out / "error.json", {"code": e.code if isinstance(e.code, int) else 1,
                                      "stderr": normalize(str(e.code), mapping)})
        dump(out / "stdout.json", [normalize(l, mapping) for l in buf.getvalue().splitlines()])
        pick = out / "work" / "pick.json"
        if pick.exists():
            dump(out / "pick.json", json.loads(normalize(pick.read_text(encoding="utf-8"), mapping)))

    elif kind == "ft_sh":
        run_ft_sh(params, out)

    elif kind in ("vn_split", "vn_layout"):
        import csv
        from trademark_ocr.vn_train import main as vn_main
        work = out / "work"
        data_root = work / "data"
        data_root.mkdir(parents=True)
        if kind == "vn_split":
            if params.get("pool") is not None:
                write_csv(data_root / "raw" / "vn_pool.csv", params["pool"])
            write_csv(data_root / "processed" / "split_test_vn.csv", params.get("test", []))
            for rel in params.get("images", []):
                touch_age(data_root / rel, 0, "jpg")
        for rel in params.get("files", []):
            touch_age(data_root / rel, 0, "x")
        for rel, target in params.get("links", {}).items():
            (data_root / rel).parent.mkdir(parents=True, exist_ok=True)
            os.symlink(target, data_root / rel)
        mapping = {str(data_root): "<DATA_ROOT>", str(work): "<WORK>"}
        try:
            vn_main([kind.split("_")[1], "--data-root", str(data_root), *params.get("args", [])])
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
            dump(out / "error.json", {"code": code, "stderr": normalize(str(e.code), mapping)})
            return out
        if kind == "vn_split":
            for name in ("train", "val"):
                with (data_root / "processed" / f"split_{name}_vn.csv").open(encoding="utf-8") as fh:
                    reader = csv.DictReader(fh)
                    dump(out / f"{name}.json", [[r["serial_number"], r["word_mark"]] for r in reader])
                    dump(out / "columns.json", reader.fieldnames)
            dump(out / "report.json", json.loads(
                (data_root / "processed" / "vn_train_split_report.json").read_text(encoding="utf-8")))
        else:
            tree = {}
            root = data_root / "lmdb_vn"
            for dirpath, dirnames, filenames in os.walk(root):
                for name in dirnames + filenames:
                    p = Path(dirpath) / name
                    if p.is_symlink():
                        tree[str(p.relative_to(root))] = "-> " + os.readlink(p)
                    elif p.is_file():
                        tree[str(p.relative_to(root))] = "file"
            dump(out / "tree.json", dict(sorted(tree.items())))

    elif kind == "config_diff":
        import yaml

        def flat(d, prefix=""):
            items = {}
            for k, v in d.items():
                key = f"{prefix}{k}"
                items.update(flat(v, key + ".") if isinstance(v, dict) else {key: v})
            return items
        a, b = (flat(yaml.safe_load((REPO / "configs" / "hydra" / f"{params[x]}.yaml")
                                    .read_text(encoding="utf-8"))) for x in ("a", "b"))
        dump(out / "diff.json", {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b))
                                 if a.get(k) != b.get(k)})

    else:
        raise ValueError(f"{name}: kind lạ {kind!r}")
    return out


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


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r)) or ["serial_number", "word_mark"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def tree_text(root: Path, mapping: dict[str, str]) -> dict[str, str]:
    """{đường dẫn tương đối: nội dung} của mọi file dưới ``root`` (đường dẫn tuyệt đối thay
    bằng placeholder để expect không phụ thuộc máy)."""
    return {str(p.relative_to(root)): normalize(p.read_text(encoding="utf-8"), mapping)
            for p in sorted(root.rglob("*")) if p.is_file()}


def write_label_lmdb(path: Path, labels: list[str]) -> None:
    """LMDB tối giản kiểu parseq (ảnh giả b"img:<nhãn>"), ghi thẳng bằng lmdb."""
    import lmdb
    path.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(path), map_size=1 << 22)
    with env.begin(write=True) as txn:
        for i, label in enumerate(labels, 1):
            txn.put(f"image-{i:09d}".encode(), f"img:{label}".encode("utf-8"))
            txn.put(f"label-{i:09d}".encode(), label.encode("utf-8"))
        txn.put(b"num-samples", str(len(labels)).encode())
    env.close()


def write_lmdb_samples(path: Path, items: list) -> None:
    """Như :func:`write_label_lmdb`, nhưng mẫu có thể là ``[nhãn, meta]``: meta ghi vào khoá
    ``meta-{i}`` như ``build_lmdb``. Ảnh giả vẫn là ``b"img:<nhãn>"``."""
    import lmdb
    path.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(path), map_size=1 << 22)
    with env.begin(write=True) as txn:
        for i, item in enumerate(items, 1):
            label, meta = (item, None) if isinstance(item, str) else item
            txn.put(f"image-{i:09d}".encode(), f"img:{label}".encode("utf-8"))
            txn.put(f"label-{i:09d}".encode(), label.encode("utf-8"))
            if meta is not None:
                txn.put(f"meta-{i:09d}".encode(), json.dumps(meta, ensure_ascii=False).encode("utf-8"))
        txn.put(b"num-samples", str(len(items)).encode())
    env.close()


def read_samples(path: Path) -> list:
    """[[nhãn, ảnh (chuỗi), meta | None], ...] của LMDB ở ``path``."""
    import lmdb
    env = lmdb.open(str(path), readonly=True, lock=False)
    with env.begin() as txn:
        n = int(txn.get(b"num-samples"))
        rows = []
        for i in range(1, n + 1):
            meta = txn.get(f"meta-{i:09d}".encode())
            rows.append([txn.get(f"label-{i:09d}".encode()).decode("utf-8"),
                         txn.get(f"image-{i:09d}".encode()).decode("utf-8", errors="replace"),
                         json.loads(meta.decode("utf-8")) if meta else None])
    env.close()
    return rows


def lmdb_tree(root: Path) -> dict:
    """{đường dẫn tương đối của data.mdb: [nhãn]} cho mọi LMDB thật dưới ``root``."""
    return {str(p.relative_to(root)): read_labels(p.parent)
            for p in sorted(root.rglob("data.mdb")) if not p.is_symlink()}


def read_labels(path: Path) -> list[str]:
    import lmdb
    env = lmdb.open(str(path), readonly=True, lock=False)
    with env.begin() as txn:
        n = int(txn.get(b"num-samples"))
        labels = [txn.get(f"label-{i:09d}".encode()).decode("utf-8") for i in range(1, n + 1)]
    env.close()
    return labels


def run_ft_prepare(params: dict, out: Path) -> None:
    from trademark_ocr.finetune_vn import main as ft_main
    work = out / "work"
    src, dst = work / "lmdb_vn", work / "lmdb_ft_vn"
    for sub, items in params.get("src", {}).items():
        write_lmdb_samples(src / sub, items)
    if "us_src" in params:
        write_lmdb_samples(work / "lmdb_us", params["us_src"])
    for rel, content in params.get("out_files", {}).items():
        touch_age(dst / rel, 0, content)
    if params.get("out_symlink"):
        (dst / "train" / "vn").mkdir(parents=True, exist_ok=True)
        os.symlink(src / "train" / "vn" / "data.mdb", dst / "train" / "vn" / "data.mdb")
    mapping = {str(work): "<WORK>"}
    try:
        res = ft_main(["prepare", "--lmdb-vn", str(src),
                       "--out", str(src if params.get("out_is_src") else dst),
                       *[a.replace("<WORK>", str(work)) for a in params.get("args", [])]])
    except SystemExit as e:
        dump(out / "error.json", {"code": e.code if isinstance(e.code, int) else 1,
                                  "stderr": normalize(str(e.code), mapping)})
        res = None
    dump(out / "result.json", {"code": res})
    layout = dst / "layout_ft.json"
    if layout.exists():
        dump(out / "layout.json", json.loads(normalize(layout.read_text(encoding="utf-8"), mapping)))
    tree = {}
    for p in sorted(dst.rglob("*")) if dst.exists() else []:
        rel = str(p.relative_to(dst))
        if p.is_symlink():
            tree[rel] = "symlink"
        elif p.name == "layout_ft.json":
            tree[rel] = "json"                    # nội dung đã có ở layout.json
        elif p.name == "data.mdb":
            try:
                tree[rel] = read_labels(p.parent)
            except Exception:                     # file giả có sẵn (không phải LMDB)
                tree[rel] = p.read_text(encoding="utf-8", errors="replace")
        elif p.is_file():
            tree[rel] = p.read_text(encoding="utf-8", errors="replace")
    dump(out / "tree.json", tree)
    samples = {}
    for p in sorted(dst.rglob("data.mdb")) if dst.exists() else []:
        try:
            samples[str(p.relative_to(dst))] = read_samples(p.parent)
        except Exception:                         # symlink hỏng hoặc file giả có sẵn
            pass
    dump(out / "samples.json", samples)
    dump(out / "src.json", {sub: read_labels(src / sub) for sub in params.get("src", {})})


#: thư mục run nhánh C theo --model (scripts/12_finetune_vn.sh): parseq -> parseq_ft_vn_c, crnn -> crnn_ft_vn;
#: --upper-labels / --us-mix N thêm hậu tố _hoa / _us<N> (vd parseq_ft_vn_c_hoa_us788)
FT_RUN_DIRS = ("parseq_ft_vn_c", "crnn_ft_vn")

#: python giả cho scripts/12: train.py ghi lệnh rồi tạo checkpoint trong hydra.run.dir; evaluate
#: chỉ ghi lệnh; các module trademark_ocr khác (finetune_vn prepare/pick-ckpt) chạy THẬT.
FAKE_FT_PY = """#!/bin/sh
echo "$*" >> "{calls}"
if [ "$1" = "-m" ]; then
  [ "$2" = "trademark_ocr.evaluate" ] && exit 0
  PYTHONPATH="{src}" exec "{real}" "$@"
fi
dir=""
for a in "$@"; do case "$a" in hydra.run.dir=*) dir="${{a#hydra.run.dir=}}";; esac; done
dir="${{dir#\\"}}"; dir="${{dir%\\"}}"
mkdir -p "$dir/checkpoints"
for c in {ckpts}; do : > "$dir/checkpoints/$c"; done
exit {rc}
"""


def run_ft_sh(params: dict, out: Path) -> None:
    work = out / "work"
    data_root = work / "data"
    state = params.get("state", {})
    build_state(state, data_root, work / "venv")
    for sub, labels in params.get("vn", {}).items():
        write_label_lmdb(data_root / "lmdb_vn" / sub, labels)
    if "us_train" in params:
        write_lmdb_samples(work / params.get("us_train_dir", "data/lmdb/train/trademark"), params["us_train"])
    for subset in params.get("tests", []):
        touch_age(data_root / "lmdb" / "test" / subset / "data.mdb", 0, "x")
    bin_dir = make_stubs(out, state)
    calls = out / "python_calls.txt"
    train = params.get("train", {})
    fake_py = out / "fake_python"
    fake_py.write_text(FAKE_FT_PY.format(calls=calls, src=REPO / "src", real=sys.executable,
                                         ckpts=" ".join(f"'{c}'" for c in train.get("ckpts", [])),
                                         rc=train.get("rc", 0)), encoding="utf-8")
    fake_py.chmod(0o755)
    runs_dir = data_root / "runs"
    env = {k: v for k, v in os.environ.items() if k not in ("DATA_ROOT", "PYTHON")}
    env.update(PATH=f"{bin_dir}:{env.get('PATH', '/usr/bin:/bin')}", PYTHON=str(fake_py))
    args = [a.replace("<WORK>", str(work)) for a in
            ["--data-root", "<WORK>/data", *params.get("args", [])]]
    proc = subprocess.run(["bash", str(REPO / "scripts" / "12_finetune_vn.sh"), *args],
                          env=env, capture_output=True, text=True, timeout=120)
    run_parents = sorted(p for p in runs_dir.iterdir() if p.name.startswith(FT_RUN_DIRS)) \
        if runs_dir.exists() else []
    new = sorted((p for parent in run_parents for p in parent.iterdir()), key=lambda p: p.name)
    mapping = {str(fake_py): "<PYTHON>", **{str(p): f"<DATA_ROOT>/runs/{p.parent.name}/<NEW{i}>"
                                           for i, p in enumerate(new, 1)},
               str(data_root): "<DATA_ROOT>", str(work): "<WORK>", str(REPO): "<REPO>"}
    lines = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    dump(out / "calls.json", [normalize(l, mapping) for l in lines])
    dump(out / "exit.json", {"code": proc.returncode})
    # dry-run không tạo run dir nên tên run (giờ chạy) không có trong mapping
    dump(out / "log.json", [re.sub(rf"((?:{'|'.join(FT_RUN_DIRS)})\w*)/\d{{4}}-\d\d-\d\d_\d\d-\d\d-\d\d",
                                   r"\1/<STAMP>", normalize(l, mapping))
                            for l in proc.stdout.splitlines() if l.startswith("[12]")])
    run_files = {}
    for rd in new:
        run_files[normalize(str(rd), mapping).rsplit("/", 1)[-1]] = sorted(
            str(p.relative_to(rd)) for p in rd.rglob("*") if p.is_file())
        if (rd / "pick_ckpt.json").exists():
            dump(out / "pick.json", json.loads(normalize((rd / "pick_ckpt.json").read_text(encoding="utf-8"), mapping)))
    dump(out / "run_files.json", run_files)
    dump(out / "ft_data.json", {p.name: lmdb_tree(p) for p in sorted(data_root.glob("lmdb_ft_vn*"))})
    forbidden = out / "forbidden.txt"
    dump(out / "forbidden.json", [normalize(l, mapping) for l in forbidden.read_text(encoding="utf-8").splitlines()]
         if forbidden.exists() else [])
    if proc.returncode != 0:
        dump(out / "error.json", {"code": proc.returncode, "stderr": normalize(proc.stderr, mapping)})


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
