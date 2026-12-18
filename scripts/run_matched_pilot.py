"""Explicit matched-pilot entrypoint. Run from the extracted project root."""

import argparse
import os
import platform
from pathlib import Path
from time import perf_counter

from evaluation.dataset import load_viwikifc
from scripts.check_reproducibility import (
    PACKAGES,
    gpu_info,
    installed_version,
    source_info,
)
from verification.matched_protocol import (
    PROTOCOL_PATH,
    build_verified_retriever,
    configured_client,
    load_protocol,
    select_pilot,
    sha256,
    verify_dataset,
)
from verification.matched_runner import run_matched

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", required=True, choices=("Qwen", "Gemini"))
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--execute", action="store_true", help="Authorize real inference")
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error("--execute is required to authorize real inference")

    path = ROOT / PROTOCOL_PATH
    protocol = load_protocol(path, args.protocol_sha256)
    inputs, _, documents = verify_dataset(protocol, load_viwikifc())
    pilot = select_pilot(inputs, protocol)
    retriever = build_verified_retriever(documents, protocol)
    client = configured_client(protocol, args.provider)

    def prepare_session():
        source = source_info(ROOT, None)
        # Capture the actual executing files even in a dirty checkout or plain upload.
        files = [Path(__file__).resolve(), ROOT / "scripts/check_reproducibility.py"]
        files.extend((ROOT / "src").rglob("*.py"))
        source["file_sha256"] = {
            path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()) for path in sorted(files)
        }
        packages = {name: installed_version(name) for name in PACKAGES}
        loading_seconds = None
        gpu = None
        if args.provider == "Qwen":
            start = perf_counter()
            client.load()
            loading_seconds = perf_counter() - start
            gpu = gpu_info(packages["torch"])
        elif not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("Set GEMINI_API_KEY before running Gemini")
        return {
            "source": source,
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "packages": packages,
                "gpu": gpu,
            },
            "model_loading_seconds": loading_seconds,
        }

    try:
        completed = run_matched(
            protocol, pilot, retriever, client, args.provider, path.parent,
            authorized=args.execute, prepare_session=prepare_session,
        )
    finally:
        if args.provider == "Gemini":
            client.close()
    print(f"{args.provider}: {completed} new terminal results out of 60 scheduled tasks")
    print(path.parent / "execution.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
