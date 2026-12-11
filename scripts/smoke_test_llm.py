"""Run the three historical Vietnamese cases through an explicitly chosen client."""

import argparse
import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# Also works when the repository is uploaded as a source snapshot, not installed.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm import GeminiClient, LLMClient, QwenClient, VerificationResult

SMOKE_CASES = [
    {"id": "S001", "claim": "Nguyễn Du là tác giả Truyện Kiều.",
     "evidence": {"E1": "Truyện Kiều do Nguyễn Du sáng tác."}, "expected": "SUPPORTED"},
    {"id": "S002", "claim": "Nguyễn Trãi là tác giả Truyện Kiều.",
     "evidence": {"E1": "Truyện Kiều do Nguyễn Du sáng tác."}, "expected": "REFUTED"},
    {"id": "S003", "claim": "Nguyễn Du từng đến Nhật Bản.",
     "evidence": {"E1": "Truyện Kiều do Nguyễn Du sáng tác."}, "expected": "NEI"},
]

# Preserve the provider-specific historical prompts as well as generation settings.
_COMMON_PROMPT = """Bạn là hệ thống kiểm chứng phát biểu tiếng Việt.

Chỉ sử dụng bằng chứng được cung cấp.

Các nhãn:
- SUPPORTED: bằng chứng hỗ trợ phát biểu.
- REFUTED: bằng chứng bác bỏ phát biểu.
- NEI: bằng chứng không đủ để kết luận.

Không sử dụng kiến thức bên ngoài.
Không tự tạo evidence ID.

Nếu kết luận NEI, trả về evidence_ids rỗng.

"""
VERIFICATION_PROMPTS = {
    "qwen": "\n" + _COMMON_PROMPT + """Chỉ trả về một JSON object hợp lệ.
Không sử dụng Markdown.

Cấu trúc:
{
    "verdict": "SUPPORTED hoặc REFUTED hoặc NEI",
    "explanation": "Giải thích ngắn bằng tiếng Việt",
    "evidence_ids": ["E1"]
}
""",
    "gemini": "\n" + _COMMON_PROMPT + """Giải thích ngắn bằng tiếng Việt.
Chỉ trả về một JSON object hợp lệ.
Không sử dụng Markdown.
""",
}


def source_revision(manual_sha: str | None = None) -> dict:
    if manual_sha is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{40}", manual_sha):
            raise ValueError("Source SHA must contain 40 hex characters")
        return {"sha": manual_sha, "origin": "manual (unverified)", "dirty": None}
    unknown = {"sha": None, "origin": "unknown", "dirty": None}
    if not (ROOT / ".git").exists():
        return unknown
    try:
        head = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if head.returncode or not re.fullmatch(r"[0-9a-fA-F]{40}", head.stdout.strip()):
            return unknown
        status = subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        return {"sha": head.stdout.strip(), "origin": "git",
                "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None}
    except (OSError, subprocess.TimeoutExpired):
        return unknown


def _environment() -> dict:
    versions = {}
    for package in (
        "google-genai", "torch", "transformers", "accelerate", "huggingface-hub",
        "safetensors", "pydantic", "marimo",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "os": platform.system(),
            "dependencies": versions}


def run_smoke_test(client: LLMClient, *, source_sha: str | None = None) -> dict:
    """Makes real requests unless a fake client is explicitly supplied by tests.

    Qwen must already be loaded. Calling this function is the opt-in to inference.
    """
    prompt = VERIFICATION_PROMPTS[client.provider]
    revision = source_revision(source_sha)
    rows = []
    for case in SMOKE_CASES:
        evidence_text = "\n".join(f"{eid}: {text}" for eid, text in case["evidence"].items())
        result = client.generate_structured(
            f"Phát biểu: {case['claim']}\n\nBằng chứng:\n{evidence_text}",
            VerificationResult, system_prompt=prompt,
            allowed_evidence_ids=case["evidence"].keys(),
        )
        predicted = result.parsed.verdict if result.status == "ok" and result.parsed else None
        rows.append({
            **case, **result.to_dict(), "predicted": predicted,
            "correct": predicted == case["expected"],
            "validation_status": "PASS" if result.status == "ok" and result.parsed else "FAIL",
            "evidence_ids": result.parsed.evidence_ids if result.parsed else None,
        })
        # Match the Gemini notebook's quota protection; never retry or switch models.
        if result.status == "error":
            break
    return {
        "report_kind": "shared_client_integration", "schema_version": 1,
        "timestamp": datetime.now(UTC).isoformat(),
        "environment": _environment(), "source": revision,
        "configuration": client.configuration(), "verification_prompt": prompt,
        "schema": VerificationResult.model_json_schema(), "smoke_tests": rows,
        "summary": {
            "expected_cases": len(SMOKE_CASES), "executed_cases": len(rows),
            "correct_cases": sum(row["correct"] for row in rows),
            "valid_json_cases": sum(row["validation_status"] == "PASS" for row in rows),
            "complete": len(rows) == len(SMOKE_CASES),
            "all_passed": len(rows) == len(SMOKE_CASES) and all(
                row["correct"] and row["validation_status"] == "PASS" for row in rows
            ),
        },
    }


def save_report(report: dict, output: Path) -> None:
    """Exclusive creation protects both historical and previous integration reports."""
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(serialized + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("gemini", "qwen"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-sha", help="Optional full SHA for an uploaded source snapshot")
    args = parser.parse_args(argv)
    if args.source_sha and not re.fullmatch(r"[0-9a-fA-F]{40}", args.source_sha):
        parser.error("--source-sha must contain 40 hex characters")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / (
        f"experiments/results/setup/{args.provider}_shared_integration_{stamp}.json"
    )
    if output.exists():
        parser.error("Output already exists; choose a new integration report filename")
    client = GeminiClient() if args.provider == "gemini" else QwenClient()
    try:
        if isinstance(client, QwenClient):
            client.load()  # Explicit CLI opt-in; never run on module import.
        report = run_smoke_test(client, source_sha=args.source_sha)
    except Exception as exc:  # noqa: BLE001 -- write safe metadata for failed runs
        # Retain a failed initialization report without exception text or credentials.
        report = {
            "report_kind": "shared_client_integration", "schema_version": 1,
            "timestamp": datetime.now(UTC).isoformat(),
            "configuration": client.configuration(), "environment": _environment(),
            "source": source_revision(args.source_sha), "smoke_tests": [],
            "initialization_error": {"error_type": type(exc).__name__},
            "summary": {"expected_cases": 3, "executed_cases": 0,
                        "complete": False, "all_passed": False},
        }
    finally:
        if isinstance(client, GeminiClient):
            client.close()
    save_report(report, output)
    print(f"Integration report saved: {output}")
    print(json.dumps(report["summary"]))
    return 0 if report["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
