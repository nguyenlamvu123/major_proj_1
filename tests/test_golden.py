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
kind = "lmdb_sample" build_lmdb CLI (--data-root <WORK>/data + params["args"]) trên LMDB nguồn
                  <WORK>/data/lmdb/train/trademark dựng từ params["src"] ([{"label", "meta"?}],
                  ảnh = b"img:<label>"; null = không tạo nguồn); params["dst_exists"] -> tạo sẵn
                  data.mdb ở đích. -> result.json (nhãn/ảnh/meta đọc lại từ thư mục mà
                  evaluate.lmdb_dir(.., "train_sample") trỏ tới), info.json (sample_info.json),
                  eval_cli.json nếu params["check_eval_cli"], error.json nếu CLI dừng
kind = "scratch_sh" scripts/10_train_scratch_50ep.sh (--data-root <WORK>/data --lmdb <WORK>/lmdb
                  --retry-sleep 0 --no-eval + params["args"]) với train.py giả (FAKE_TRAIN):
                  params["fake"] = {"fail": [lần gọi thoát 1], "ckpt_on_fail", "hang": [lần gọi
                  treo]}; params["state"] như plan (runs/crnn/<ts> + files); params["live_run"] =
                  ts của run có main.pid trỏ tới "python train.py" còn sống; params["signal"] =
                  tín hiệu gửi vào script khi train.py giả đang treo.
                  -> calls.json, exit.json, log.json (dòng "[..."), runs_after.json, logs.json,
                     forbidden.json, signal.json {"python_alive_after"}, error.json nếu exit ≠ 0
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

    elif kind == "lmdb_sample":
        from trademark_ocr.build_lmdb import main as lmdb_main
        from trademark_ocr.build_lmdb import read_meta
        from trademark_ocr.evaluate import build_parser as eval_parser
        from trademark_ocr.evaluate import lmdb_dir
        work = out / "work"
        data_root = work / "data"
        if params.get("src") is not None:
            write_src_lmdb(data_root / "lmdb" / "train" / "trademark", params["src"])
        dst = lmdb_dir(data_root, "train_sample")
        if params.get("dst_exists"):
            touch_age(dst / "data.mdb", 0, "cũ")
        mapping = {str(data_root): "<DATA_ROOT>", str(work): "<WORK>"}
        try:
            lmdb_main(["--data-root", str(data_root),
                       *[a.replace("<WORK>", str(work)) for a in params["args"]]])
        except SystemExit as e:
            # SystemExit("thông báo") -> mã 1; argparse -> mã 2
            code = e.code if isinstance(e.code, int) else 1
            dump(out / "error.json", {"code": code, "stderr": normalize(str(e.code), mapping)})
            return out
        import lmdb
        # Một env duy nhất: mở cùng LMDB hai lần trong một tiến trình là lỗi của LMDB.
        rows = []
        env = lmdb.open(str(dst), readonly=True, lock=False)
        with env.begin() as txn:
            for i in range(1, int(txn.get(b"num-samples")) + 1):
                rows.append({"idx": i,
                             "label": txn.get(f"label-{i:09d}".encode()).decode("utf-8"),
                             "image": txn.get(f"image-{i:09d}".encode()).decode("utf-8"),
                             "meta": read_meta(txn, i)})
        env.close()
        dump(out / "result.json", rows)
        info = json.loads((dst / "sample_info.json").read_text(encoding="utf-8"))
        info["source"] = normalize(info["source"], mapping)
        dump(out / "info.json", info)
        if params.get("check_eval_cli"):
            a = eval_parser().parse_args(["--ckpt", "x.ckpt", "--subset", "train_sample"])
            dump(out / "eval_cli.json", {"subset": a.subset,
                                         "lmdb_dir": normalize(str(lmdb_dir(data_root, a.subset)),
                                                               mapping)})

    elif kind == "scratch_sh":
        run_scratch(params, out)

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

    else:
        raise ValueError(f"{name}: kind lạ {kind!r}")
    return out


#: train.py giả cho scripts/10: ghi lệnh, đếm lần gọi; lần gọi thuộc {hang} thì ghi pid rồi treo
#: (đợi bị dừng), thuộc {fail} thì thoát 1 (có ckpt trước khi chết nếu {ckpt_on_fail}),
#: còn lại ghi checkpoints/last.ckpt vào hydra.run.dir rồi thoát 0 — như một lần train xong.
FAKE_TRAIN = """#!/bin/sh
echo "$*" >> "{calls}"
n=$(( $(cat "{count}" 2>/dev/null || echo 0) + 1 )); echo "$n" > "{count}"
dir=""
for a in "$@"; do case "$a" in hydra.run.dir=*) dir="${{a#hydra.run.dir=}}";; esac; done
dir="${{dir#\\"}}"; dir="${{dir%\\"}}"
case " {hang} " in *" $n "*) echo $$ > "{started}"; exec sleep 30;; esac
case " {fail} " in *" $n "*)
  if {ckpt_on_fail}; then mkdir -p "$dir/checkpoints"; echo ck > "$dir/checkpoints/last.ckpt"; fi
  exit 1;; esac
mkdir -p "$dir/checkpoints"; echo ck > "$dir/checkpoints/last.ckpt"
"""


def run_scratch(params: dict, out: Path) -> None:
    """scripts/10_train_scratch_50ep.sh với train.py giả. stdout/stderr ghi ra FILE chứ không
    qua pipe: tiến trình con mồ côi (sleep của monitor) giữ pipe sẽ làm test treo tới timeout."""
    import signal

    work = out / "work"
    data_root = work / "data"
    state = params.get("state", {})
    build_state(state, data_root, work / "venv")
    bin_dir = make_stubs(out, state)
    runs = data_root / "runs" / "crnn"
    fake = params.get("fake", {})
    calls, started = out / "python_calls.txt", out / "started.pid"
    fake_py = out / "fake_python"
    fake_py.write_text(FAKE_TRAIN.format(
        calls=calls, count=out / "count.txt", started=started,
        hang=" ".join(map(str, fake.get("hang", []))), fail=" ".join(map(str, fake.get("fail", []))),
        ckpt_on_fail="true" if fake.get("ckpt_on_fail") else "false"), encoding="utf-8")
    fake_py.chmod(0o755)
    live = None
    if params.get("live_run"):
        # tiến trình "train.py" còn sống của một lần chạy khác, pid ghi vào main.pid của run đó
        live = subprocess.Popen(["bash", "-c", 'exec -a "python train.py" sleep 30'])
        (runs / params["live_run"] / "main.pid").write_text(f"{live.pid}\n", encoding="utf-8")
    before = {p.name for p in runs.iterdir()} if runs.exists() else set()
    env = {k: v for k, v in os.environ.items() if k not in ("DATA_ROOT", "PYTHON", "LMDB")}
    env.update(PATH=f"{bin_dir}:{env.get('PATH', '/usr/bin:/bin')}", PYTHON=str(fake_py))
    args = ["--data-root", str(data_root), "--lmdb", str(work / "lmdb"), "--status-every", "3600",
            "--retry-sleep", "0", "--no-eval", *params.get("args", [])]
    py_alive = None
    with open(out / "stdout.txt", "w") as so, open(out / "stderr.txt", "w") as se:
        proc = subprocess.Popen(["bash", str(REPO / "scripts" / "10_train_scratch_50ep.sh"), *args],
                                env=env, stdout=so, stderr=se)
        if params.get("signal"):
            deadline = time.time() + 15
            while not (started.exists() and started.read_text().strip()) and time.time() < deadline:
                time.sleep(0.1)
            proc.send_signal(getattr(signal, params["signal"]))
        try:
            code = proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait()
    if params.get("signal") and started.exists():
        time.sleep(0.5)
        pid = int(started.read_text())
        try:
            os.kill(pid, 0)
            py_alive = True
            os.kill(pid, signal.SIGKILL)       # dọn để không để lại tiến trình treo
        except ProcessLookupError:
            py_alive = False
    if live:
        live.kill()
        live.wait()

    new = sorted({p.name for p in runs.iterdir()} - before) if runs.exists() else []
    mapping = {str(fake_py): "<PYTHON>", **{str(runs / n): f"<DATA_ROOT>/runs/crnn/<NEW{i}>"
                                           for i, n in enumerate(new, 1)},
               str(data_root): "<DATA_ROOT>", str(work): "<WORK>", str(REPO): "<REPO>"}

    def norm(line: str) -> str:
        line = normalize(line, mapping)
        line = re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d( \S+)?", "<DATE>", line)
        line = re.sub(r"_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d\.log", "_<STAMP>.log", line)
        return re.sub(r"(pid[ =])\d+", r"\1<PID>", line)

    def lines(path: Path) -> list[str]:
        return path.read_text(encoding="utf-8").splitlines() if path.exists() else []

    dump(out / "calls.json", [norm(l) for l in lines(calls)])
    dump(out / "exit.json", {"code": code})
    dump(out / "log.json", [norm(l) for l in lines(out / "stdout.txt") if l.startswith("[")])
    after = {}
    for rd in sorted(runs.iterdir()) if runs.exists() else []:
        status = lines(rd / "status.log")
        after[norm(str(rd)).rsplit("/", 1)[-1]] = {
            "files": sorted(str(p.relative_to(rd)) for p in rd.rglob("*") if p.is_file()),
            "status_head": norm(status[0]) if status else None,
            "status_marks": [norm(l) for l in status if l.startswith("[")]}
    dump(out / "runs_after.json", after)
    dump(out / "logs.json", sorted(norm(p.name) for p in (data_root / "logs").glob("*"))
         if (data_root / "logs").exists() else [])
    forbidden = lines(out / "forbidden.txt")
    dump(out / "forbidden.json", [normalize(f, mapping) for f in forbidden])
    if py_alive is not None:
        dump(out / "signal.json", {"python_alive_after": py_alive})
    if code != 0:
        dump(out / "error.json", {"code": code, "stderr": "\n".join(norm(l) for l in lines(out / "stderr.txt"))})


def write_src_lmdb(path: Path, samples: list[dict]) -> None:
    """LMDB nguồn giả, ghi thẳng bằng lmdb (không qua build_lmdb đang được kiểm): ảnh là
    b"img:<nhãn>" để so lại từng byte; ``meta`` có thì ghi khoá meta-* như nhánh 16."""
    import lmdb
    path.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(path), map_size=1 << 24)
    with env.begin(write=True) as txn:
        for i, s in enumerate(samples, 1):
            txn.put(f"image-{i:09d}".encode(), f"img:{s['label']}".encode("utf-8"))
            txn.put(f"label-{i:09d}".encode(), s["label"].encode("utf-8"))
            if s.get("meta"):
                txn.put(f"meta-{i:09d}".encode(), json.dumps(s["meta"]).encode("utf-8"))
        txn.put(b"num-samples", str(len(samples)).encode())
    env.close()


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
