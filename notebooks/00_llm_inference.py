# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "marimo==0.26.1",
#     "pandas",
#     "pydantic==2.14.1",
#     "torch==2.11.0+cu130",
#     "transformers==5.20.1",
#     "accelerate==1.16.0",
#     "huggingface-hub==2.2.0",
#     "safetensors==0.8.0",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu130" }
#
# [[tool.uv.index]]
# name = "pytorch-cu130"
# url = "https://download.pytorch.org/whl/cu130"
# explicit = true
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as mo
    import subprocess

    gpu_status = subprocess.run(
        ["nvidia-smi"],
        capture_output=True,
        text=True,
    )

    print(gpu_status.stdout)
    print(gpu_status.stderr)
    return (mo,)


@app.cell
def _():
    import torch

    cuda_available = torch.cuda.is_available()

    gpu_info = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
    }

    if cuda_available:
        gpu_info.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_count": torch.cuda.device_count(),
            "vram_gib": round(
                torch.cuda.get_device_properties(0)
                .total_memory / 1024**3, 2
            ),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "compute_capability": torch.cuda.get_device_capability(0),
        })

    gpu_info
    return cuda_available, gpu_info, torch


@app.cell
def _(cuda_available, mo, torch):
    mo.stop(
        not cuda_available,
        mo.md("CUDA is not available.")
    )

    gpu_tensor = torch.tensor(
        [1.0, 2.0, 3.0],
        device="cuda:0"
    )

    gpu_result = (gpu_tensor * 2).tolist()

    gpu_result


@app.cell
def _():
    import transformers
    import accelerate
    import huggingface_hub
    import safetensors
    import pydantic

    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
    )

    return (
        AutoModelForCausalLM,
        AutoTokenizer,
        accelerate,
        huggingface_hub,
        pydantic,
        safetensors,
        transformers,
    )


@app.cell
def _(accelerate, huggingface_hub, pydantic, safetensors, torch, transformers):
    llm_dependencies = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "huggingface-hub": huggingface_hub.__version__,
        "safetensors": safetensors.__version__,
        "pydantic": pydantic.__version__,
    }

    llm_dependencies
    return (llm_dependencies,)


@app.cell
def _():
    import os as _os
    import sys as _sys
    from pathlib import Path as _Path

    _start = _Path(_os.environ.get("VIWIKIFC_REPO_ROOT", _Path.cwd())).resolve()
    _root = next(
        (path for path in (_start, *_start.parents) if (path / "src/llm/__init__.py").is_file()),
        None,
    )
    if _root is None:
        raise FileNotFoundError("Upload src/llm and set VIWIKIFC_REPO_ROOT to the repository root.")
    _sys.path.insert(0, str(_root / "src"))
    from llm import QwenConfig

    qwen_config = QwenConfig()
    return (qwen_config,)


@app.cell
def _(mo):
    load_qwen = mo.ui.run_button(
        label="Load Qwen3-8B"
    )

    load_qwen
    return (load_qwen,)


@app.cell
def _():
    import time

    return (time,)


@app.cell
def _(
    AutoModelForCausalLM,
    AutoTokenizer,
    cuda_available,
    qwen_config,
    load_qwen,
    mo,
    time,
    torch,
):
    mo.stop(not load_qwen.value)

    mo.stop(
        not cuda_available or not torch.cuda.is_bf16_supported(),
        mo.md("CUDA with BF16 support is required for this setup.")
    )

    load_started = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(
        qwen_config.model,
        revision=qwen_config.revision,
    )

    model = AutoModelForCausalLM.from_pretrained(
        qwen_config.model,
        revision=qwen_config.revision,
        torch_dtype=getattr(torch, qwen_config.dtype),
    )

    model = model.to(qwen_config.device)

    model.eval()

    torch.cuda.synchronize()

    model_load_seconds = round(
        time.perf_counter() - load_started, 2
    )

    model_load_info = {
        "model": qwen_config.model,
        "revision": qwen_config.revision,
        "dtype": str(model.dtype),
        "device": str(model.device),
        "parameters": model.num_parameters(),
        "load_seconds": model_load_seconds,
        "gpu_allocated_gib": round(
            torch.cuda.memory_allocated() / 1024**3, 2
        ),
    }

    model_load_info
    return model, model_load_info, tokenizer


@app.cell
def _(model, qwen_config, time, tokenizer, torch):
    def generate_qwen(
        user_prompt: str,
        system_prompt: str = "Bạn là một trợ lý AI.",
    ):
        messages = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=qwen_config.enable_thinking,
        )

        inputs = tokenizer(
            text,
            return_tensors="pt",
        ).to(model.device)

        input_tokens = inputs["input_ids"].shape[-1]

        torch.manual_seed(qwen_config.seed)

        torch.cuda.synchronize()
        started = time.perf_counter()

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=qwen_config.max_new_tokens,
                do_sample=qwen_config.do_sample,
                temperature=qwen_config.temperature,
                top_p=qwen_config.top_p,
                top_k=qwen_config.top_k,
                min_p=qwen_config.min_p,
                pad_token_id=tokenizer.eos_token_id,
            )

        torch.cuda.synchronize()

        latency = time.perf_counter() - started

        output_ids = generated_ids[0, input_tokens:]

        response = tokenizer.decode(
            output_ids,
            skip_special_tokens=True,
        ).strip()

        output_tokens = len(output_ids)

        return {
            "response": response,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_seconds": round(latency, 4),
            "tokens_per_second": round(
                output_tokens / max(latency, 1e-9), 2
            ),
        }

    return (generate_qwen,)


@app.cell
def _(mo):
    run_vietnamese_test = mo.ui.run_button(
        label="Test Vietnamese Inference"
    )

    run_vietnamese_test
    return (run_vietnamese_test,)


@app.cell
def _(generate_qwen, mo, run_vietnamese_test):
    mo.stop(not run_vietnamese_test.value)

    vietnamese_result = generate_qwen(
        "Giải thích Retrieval-Augmented Generation "
        "bằng tiếng Việt trong 3 câu ngắn."
    )

    vietnamese_result
    return (vietnamese_result,)


@app.cell
def _():
    from typing import Literal
    from pydantic import BaseModel


    class VerificationResult(BaseModel):
        verdict: Literal[
            "SUPPORTED",
            "REFUTED",
            "NEI",
        ]

        explanation: str
        evidence_ids: list[str]

    return (VerificationResult,)


@app.cell
def _():
    VERIFICATION_SYSTEM_PROMPT = """
    Bạn là hệ thống kiểm chứng phát biểu tiếng Việt.

    Chỉ sử dụng bằng chứng được cung cấp.

    Các nhãn:
    - SUPPORTED: bằng chứng hỗ trợ phát biểu.
    - REFUTED: bằng chứng bác bỏ phát biểu.
    - NEI: bằng chứng không đủ để kết luận.

    Không sử dụng kiến thức bên ngoài.
    Không tự tạo evidence ID.

    Nếu kết luận NEI, trả về evidence_ids rỗng.

    Chỉ trả về một JSON object hợp lệ.
    Không sử dụng Markdown.

    Cấu trúc:
    {
        "verdict": "SUPPORTED hoặc REFUTED hoặc NEI",
        "explanation": "Giải thích ngắn bằng tiếng Việt",
        "evidence_ids": ["E1"]
    }
    """
    return (VERIFICATION_SYSTEM_PROMPT,)


@app.cell
def _():
    smoke_cases = [
        {
            "id": "S001",
            "claim": "Nguyễn Du là tác giả Truyện Kiều.",
            "evidence": {
                "E1": "Truyện Kiều do Nguyễn Du sáng tác."
            },
            "expected": "SUPPORTED",
        },
        {
            "id": "S002",
            "claim": "Nguyễn Trãi là tác giả Truyện Kiều.",
            "evidence": {
                "E1": "Truyện Kiều do Nguyễn Du sáng tác."
            },
            "expected": "REFUTED",
        },
        {
            "id": "S003",
            "claim": "Nguyễn Du từng đến Nhật Bản.",
            "evidence": {
                "E1": "Truyện Kiều do Nguyễn Du sáng tác."
            },
            "expected": "NEI",
        },
    ]
    return (smoke_cases,)


@app.cell
def _(VERIFICATION_SYSTEM_PROMPT, VerificationResult, generate_qwen):
    def verify_claim(claim, evidence):
        evidence_text = "\n".join(
            f"{eid}: {text}"
            for eid, text in evidence.items()
        )

        prompt = (
            f"Phát biểu: {claim}\n\n"
            f"Bằng chứng:\n{evidence_text}"
        )

        result = generate_qwen(
            user_prompt=prompt,
            system_prompt=VERIFICATION_SYSTEM_PROMPT,
        )

        try:
            parsed = VerificationResult.model_validate_json(
                result["response"]
            )

            if not set(parsed.evidence_ids).issubset(evidence):
                raise ValueError("Invalid evidence IDs")

            if parsed.verdict == "NEI":
                if parsed.evidence_ids:
                    raise ValueError("Expected empty evidence IDs")
            elif not parsed.evidence_ids:
                raise ValueError("Missing supporting evidence IDs")

            return {
                **result,
                "validation_status": "PASS",
                "parsed": parsed.model_dump(),
            }

        except ValueError as exc:
            return {
                **result,
                "validation_status": "FAIL",
                "error": str(exc),
                "parsed": None,
            }

    return (verify_claim,)


@app.cell
def _(mo):
    run_verification = mo.ui.run_button(
        label="Run Fact Verification Smoke Test"
    )

    run_verification
    return (run_verification,)


@app.cell
def _(mo, run_verification, smoke_cases, verify_claim):
    mo.stop(not run_verification.value)

    smoke_results = []

    for _case in smoke_cases:
        _result = verify_claim(
            claim=_case["claim"],
            evidence=_case["evidence"],
        )

        _parsed = _result["parsed"]

        _predicted = (
            _parsed["verdict"]
            if _parsed is not None
            else None
        )

        smoke_results.append({
            "id": _case["id"],
            "claim": _case["claim"],
            "evidence": _case["evidence"],
            "expected": _case["expected"],
            "predicted": _predicted,
            "correct": _predicted == _case["expected"],
            **_result,
        })

    smoke_results
    return (smoke_results,)


@app.cell
def _(mo, smoke_results):
    import pandas as pd

    smoke_df = pd.DataFrame(smoke_results)

    mo.ui.table(
        smoke_df[
            [
                "id",
                "expected",
                "predicted",
                "correct",
                "validation_status",
                "input_tokens",
                "output_tokens",
                "latency_seconds",
            ]
        ]
    )


@app.cell
def _(
    qwen_config,
    VERIFICATION_SYSTEM_PROMPT,
    gpu_info,
    llm_dependencies,
    mo,
    model_load_info,
    smoke_results,
    vietnamese_result,
):
    import json
    import platform

    from datetime import datetime, timezone
    from dataclasses import asdict as _asdict

    qwen_report = {
        "phase": "1.4B.3",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "gpu": gpu_info,
        "dependencies": llm_dependencies,
        "model": model_load_info,
        "generation_config": _asdict(qwen_config),
        "verification_prompt": VERIFICATION_SYSTEM_PROMPT,
        "vietnamese_test": vietnamese_result,
        "smoke_tests": smoke_results,
    }

    qwen_report_json = json.dumps(
        qwen_report,
        ensure_ascii=False,
        indent=2,
    )

    mo.download(
        data=qwen_report_json.encode("utf-8"),
        filename="qwen3_8b_development_smoke_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json",
        mimetype="application/json",
        label="Download Qwen3-8B Report",
    )


if __name__ == "__main__":
    app.run()
