# Phase 1.6.7 — Source-only diagnostic runbook

Ngày 23/12/2026. Protocol source_only_dev_pilot_v1 đã freeze, SHA-256
`2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a`.
30 claims dev, Qwen3-8B pinned, đúng một attempt/claim, neutral E1. Không
chỉnh prompt, nhãn, seed, revision, journal hay retry lỗi. Source-only là
chẩn đoán với nguồn gắn với dataset, không phải oracle hoàn hảo.

## Local verification (23/12)

`pytest -q -s -p no:cacheprovider .ai-bridge/test_phase167_inherited_bytes.py .ai-bridge/test_phase167_notebook.py tests/test_source_only.py`: exit 0, 51 passed, 4 Pandas4Warning từ matched_protocol.py:92. Strict Marimo 06/07 PASS. E1–E10 replay offline, E11/E12 pending khi chưa có journal. Test fake journal kiểm tra 30 rows, 3 failures, paired outcomes, source miss, và rejection khi sửa report. Lượt strict check đầu phát hiện 2 branch expressions; đã sửa và rerun PASS. 24/24 working raw pins PASS, prospective filters 24/24 PASS; 5 HEAD blobs historical còn mismatch cho tới commit. Không có GPU inference, snapshot, stage, commit hay push. Notebook 07 E1–E9 giữ nguyên; phần mới chưa replay với output Molab thật.

## A. Local — researcher tự commit/export

Chạy PowerShell trong repo. Kiểm tra git status và diff trước khi stage.
Chỉ scope dưới đây. Không đưa B3/B4/M1, graphify-out, archive hoặc context
đang thay đổi của Phase 2/3 vào snapshot này. Kiểm tra 24 raw pins và
prospective filters đã được thực hiện. Hãy giữ nguyên 5 artifact B1 (CRLF).

```powershell
Set-Location D:\NCKH\vietnamese-agentic-rag
$py = Join-Path $PWD '.venv\Scripts\python.exe'
if (git diff --cached --name-only) { throw "Index already contains changes" }
$files = @(
    '.gitattributes'
    'experiments/results/b1/gemini/b1_gemini_dev_20261213T073956860076Z.json'
    'experiments/results/b1/gemini/b1_gemini_predictions_20261213T073956860076Z.jsonl'
    'experiments/results/b1/gemini/b1_gemini_resume_recovered.json'
    'experiments/results/b1/qwen/b1_qwen_dev_20261213T085335345309Z.json'
    'experiments/results/b1/qwen/b1_qwen_predictions_20261213T085335345309Z.jsonl'
    'notebooks/07_error_analysis.py'
    'src/evaluation/source_only_review.py'
    'tests/test_source_only.py'
    'docs/research/PHASE_1_6_7_MOLAB.md'
)
git add -- $files
if ($LASTEXITCODE -ne 0) { throw "Stage failed" }
# Force re-read of only the five already tracked historical files.
# Their current -text attributes require the exact raw bytes, including CRLF.
$historical = @($files | Where-Object { $_ -like 'experiments/results/b1/*' })
git add --renormalize -- $historical
if ($LASTEXITCODE -ne 0) { throw "Historical stage failed" }
$added = @(git diff --cached --name-only)
if (Compare-Object ($files | Sort-Object) ($added | Sort-Object)) { throw "Scope mismatch" }
& $py .ai-bridge/test_phase167_inherited_bytes.py --index
if ($LASTEXITCODE -ne 0) { throw "Staged raw artifact mismatch" }
git -c core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol diff --cached --check
if ($LASTEXITCODE -ne 0) { throw "Diff check failed" }
git diff --cached --stat
git commit -m "feat(evaluation): prepare source-only diagnostic review and preserve historical bytes"
if ($LASTEXITCODE -ne 0) { throw "Commit failed" }
& $py .ai-bridge/test_phase167_inherited_bytes.py --head
if ($LASTEXITCODE -ne 0) { throw "Committed raw artifact mismatch" }
$sha = git rev-parse HEAD
$short = $sha.Substring(0,7)
$wt = "D:\NCKH\rag-source-only-$short"
$zip = "$wt.zip"
git worktree add --detach $wt $sha
if ($LASTEXITCODE -ne 0) { throw "Worktree failed" }
& $py "$wt\scripts\check_reproducibility.py" --export-source $zip
if ($LASTEXITCODE -ne 0) { throw "Export failed" }
Get-FileHash -Algorithm SHA256 $zip
```

Lưu zip + manifest do script tạo, upload cùng nhau vào /marimo Molab.
Không xóa local worktree hoặc file ngoài scope. Nếu commit có thay đổi do
agent khác thực hiện, xem lại scope và source SHA. Không dùng git add .

## B. Molab — E10a chuẩn bị snapshot

Mở session GPU đã dùng cho matched nếu còn. Upload hai file vào /marimo.
Tạo Marimo notebook điều khiển riêng hoặc dùng cell Python. Sửa đường dẫn
archive nếu có nhiều file. Chạy E10a trước khi nhập bất cứ module HF nào.

```python
import os, sys, json, hashlib, zipfile, shutil, subprocess
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
archives = sorted(Path("/marimo").glob("rag-source-only-*.zip"))
assert len(archives) == 1, "Choose exact uploaded archive path manually"
archive = archives[0]
sidecar = archive.with_suffix(".manifest.json")
snapshot = json.loads(sidecar.read_bytes())
assert snapshot["archive_name"] == archive.name
assert hashlib.sha256(archive.read_bytes()).hexdigest() == snapshot["archive_sha256"]
root = Path("/marimo") / archive.stem
if not root.exists():
    with zipfile.ZipFile(archive) as z:
        assert all((root / name).resolve().is_relative_to(root.resolve()) for name in z.namelist())
        root.mkdir()
        z.extractall(root)
    shutil.copyfile(archive, root / archive.name)
    shutil.copyfile(sidecar, root / "source_manifest.json")
else:
    assert (root / "source_manifest.json").read_bytes() == sidecar.read_bytes()
# Reuse the previously locked project environment if it still exists.
python = Path("/marimo/rag-matched-e5d02a7-venv/bin/python")
assert python.is_file(), "Restore locked environment first"
env = dict(os.environ, PYTHONPATH=f"{root}/src:{root}", RAG_ANALYSIS_ROOT=str(root))
def run_source_command(*args):
    subprocess.run([str(python), *args], cwd=root, env=env, check=True)
run_source_command("-m", "scripts.check_reproducibility", "--source-only")
print("Snapshot SHA:", snapshot["git_sha"])
```

Nếu không còn locked venv, tái tạo theo cách đã chạy Phase 1.6.6
(uv sync --locked --extra qwen, path môi trường riêng; dùng uv.lock của
snapshot). Sau đó đổi biến python sang bin/python tương ứng. Không thay
torch/model revisions. Chỉ tải dependency khi cần; không tự tải model.
Nếu cached dataset/model không có, báo đầu ra lỗi để chuẩn bị lại cache.

## C. Molab — E10b read-only preflight

Chạy ở cell tiếp theo (cùng các biến E10a).

```python
protocol_sha = "2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a"
artifact_dir = root / "experiments/results/error_analysis/source_only_dev_pilot_v1"
assert hashlib.sha256((artifact_dir / "protocol.json").read_bytes()).hexdigest() == protocol_sha
assert (artifact_dir / "protocol.json").read_bytes() == (artifact_dir / "protocol_candidate.json").read_bytes()
run_source_command("-c", """
from importlib.metadata import version
import torch
pins = {"torch": "2.11.0+cu130", "transformers": "5.20.1",
        "accelerate": "1.16.0", "huggingface-hub": "2.2.0",
        "safetensors": "0.8.0", "google-genai": "2.31.0"}
for name, expected in pins.items():
    observed = version(name)
    print(name, observed)
    assert observed == expected, name
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.isfinite(torch.ones(2, dtype=torch.bfloat16, device="cuda").sum()).item()
print("Locked runtime and BF16: PASS")
""")
run_source_command("-m", "scripts.run_source_only_pilot", "--check")
print("Frozen source-only preflight: PASS")
print("Existing artifacts:", sorted(p.name for p in artifact_dir.iterdir()))
```

Expected: candidate fingerprints PASS, 30 tasks, no live calls.

## D. Molab — E10c 30 tasks (chạy thủ công khi researcher cho phép)

Only run after E10b passes. Tắt auto-run cho cell thực nghiệm, tránh chạy
song song. Lệnh có authorization riêng. Không thực hiện bước này từ local.

```python
run_source_command("-m", "scripts.run_source_only_pilot", "--execute",
                   "--authorize-inference", "--protocol-sha256", protocol_sha)
```

Kỳ vọng lần đầu 30 new terminal results out of 30 planned. Journal ghi bền
mỗi task. Khi bị ngắt, giữ nguyên artifact và runtime. Nếu có ambiguous started
task, dừng và gửi traceback; không xóa journal hoặc retry một task đã started.

## E. Molab — E11 offline report

```python
run_source_command("-m", "scripts.evaluate_source_only_pilot", "--write-report")
# Nếu report và manifest đã tồn tại từ lần trước: dùng lệnh không flag
# để replay read-only, không ghi đè.
for name in ("protocol.json", "execution.jsonl", "report.json", "manifest.json"):
    raw = (artifact_dir / name).read_bytes()
    print(name, len(raw), hashlib.sha256(raw).hexdigest())
```

Gửi lại output classification, paired_correctness, SHA-256 và ba file
execution.jsonl, report.json, manifest.json. Giữ protocol nguyên vẹn.
Có thể zip ba file này riêng bằng Python zipfile hoặc tải từng file từ Molab.

## F. Molab — E12 học và phân tích (không inference)

Chạy notebook 07 mới bằng kernel có dependencies dự án. Set
RAG_ANALYSIS_ROOT tới root của snapshot trước khi chạy notebook. E1–E9 giữ
nguyên; E10 kiểm tra journal; E11 replay kết quả; E12 hiển thị các ca cần review.
Nếu notebook tự động chạy khi thiếu journal, E11/E12 sẽ báo pending hoặc không
có bảng, không sinh kết quả giả. Gửi lại nội dung E11/E12. Nếu journal không
đủ 30 terminal, chưa đánh giá, chưa đóng phase.

## G. Local — sau khi có kết quả thật

Nhập raw files theo đúng SHA, replay offline bằng dataset ghim, so sánh
all-planned và both-valid, review từng ca source-only sai/B2 sai hoặc
source miss. Giữ official gold. Gắn cờ human judgement riêng. Missing evidence
không đồng nghĩa contradiction; đặc biệt review claim mơ hồ, source không đủ
và label disagreement. So sánh source-only với B2 là descriptive diagnostic,
không kết luận BM25 kém/hơn hoặc verifier là nguyên nhân duy nhất.

Phase 1.6.7 chỉ chốt khi đủ journal/report/manifest và researcher duyệt
kết luận. Không cần chạy lại B1/B2/Gemini hay 8 ca review đã hoàn thành.
