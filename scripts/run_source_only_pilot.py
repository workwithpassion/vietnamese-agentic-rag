"""Source-only pilot CLI. By default, independently check the candidate offline."""

import argparse
import os
import platform
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Read-only candidate verification (default)")
    mode.add_argument("--freeze", action="store_true", help="Explicit separate candidate freeze")
    mode.add_argument("--execute", action="store_true", help="Explicit live Qwen diagnostic")
    parser.add_argument("--approve-freeze", action="store_true")
    parser.add_argument("--authorize-inference", action="store_true")
    parser.add_argument("--protocol-sha256")
    args = parser.parse_args(argv)
    if args.freeze != args.approve_freeze or args.execute != args.authorize_inference:
        parser.error("Freeze and execution require their separate explicit approval flags")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from evaluation.dataset import load_viwikifc
    from verification.source_only_protocol import (
        ARTIFACT_DIR,
        CANDIDATE_SHA256,
        freeze_candidate,
        prepare_candidate,
        require_frozen,
    )

    if (args.freeze or args.execute) and args.protocol_sha256 != CANDIDATE_SHA256:
        parser.error("Exact candidate SHA-256 required")
    protocol, tasks, _ = prepare_candidate(ROOT, load_viwikifc())
    directory = ROOT / ARTIFACT_DIR
    print("Source mapping SHA-256:", protocol["source_mapping_sha256"])
    print("Task payload SHA-256:", protocol["task_payload_sha256"])
    print("Candidate protocol SHA-256:", CANDIDATE_SHA256)
    if args.freeze:
        freeze_candidate(directory, protocol, tasks, args.protocol_sha256, approved=args.approve_freeze)
        print("Approved candidate frozen")
    elif args.execute:
        require_frozen(directory, protocol, args.protocol_sha256)
        from llm.qwen_client import QwenClient, QwenConfig
        from scripts.check_reproducibility import (
            PACKAGES,
            gpu_info,
            installed_version,
            source_info,
        )
        from verification.matched_protocol import sha256
        from verification.source_only_runner import run_source_only

        settings = {key: value for key, value in protocol["backbone"].items() if key != "provider"}

        def client_factory():
            return QwenClient(QwenConfig(**settings))

        def prepare_session(client):
            source = source_info(ROOT, None)
            files = [Path(__file__).resolve(), ROOT / "scripts/check_reproducibility.py"]
            files.extend((ROOT / "src").rglob("*.py"))
            source["file_sha256"] = {
                path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()) for path in sorted(files)
            }
            packages = {name: installed_version(name) for name in PACKAGES}
            start = perf_counter()
            client.load()
            loading_seconds = perf_counter() - start
            return {
                "source": source, "model_loading_seconds": loading_seconds,
                "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                "packages": packages, "gpu": gpu_info(packages["torch"])},
            }

        count = run_source_only(protocol, tasks, directory, expected_sha256=args.protocol_sha256,
                                authorized=args.authorize_inference, client_factory=client_factory,
                                prepare_session=prepare_session)
        print(f"{count} new terminal results out of 30 planned")
    else:
        print("Candidate equivalence: PASS; planned tasks: 30; read-only check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
