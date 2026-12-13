# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#     "marimo==0.26.1",
#     "google-genai==2.31.0",
#     "pydantic==2.14.1",
#     "pandas",
#     "python-dotenv==1.2.4",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as gmo
    import os as gos
    import time as gtime
    import json as gjson
    import platform as gplatform
    import pandas as gpd

    from google import genai
    from google.genai import types as gtypes
    from google.genai import errors as gerrors

    from typing import Literal as GLiteral
    from pydantic import BaseModel as GBaseModel
    from importlib.metadata import version as gversion
    from datetime import datetime as GDatetime
    from datetime import timezone as GTimezone
    from dotenv import load_dotenv

    return (
        GBaseModel,
        GDatetime,
        GLiteral,
        GTimezone,
        genai,
        gerrors,
        gjson,
        gmo,
        gos,
        gpd,
        gplatform,
        gtime,
        gtypes,
        gversion,
    )


@app.cell
def _(gos, gplatform, gversion):
    gemini_environment = {
        "python": gplatform.python_version(),
        "google-genai": gversion("google-genai"),
        "pydantic": gversion("pydantic"),
        "marimo": gversion("marimo"),
        "api_key_available": bool(
            gos.getenv("GEMINI_API_KEY")
        ),
    }

    gemini_environment
    return (gemini_environment,)


@app.cell
def _(gos, gmo):
    from dataclasses import asdict as _asdict

    _os = gos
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
    from llm import GeminiConfig

    gemini_config = {"provider": "google", **_asdict(GeminiConfig())}
    gmo.ui.table([gemini_config])
    return (gemini_config,)


@app.cell
def _(gemini_config, genai, gmo, gos, gtypes):
    gmo.stop(
        not gos.getenv("GEMINI_API_KEY"),
        gmo.md("Missing GEMINI_API_KEY")
    )

    gemini_client = genai.Client(
        api_key=gos.environ["GEMINI_API_KEY"],
        vertexai=False,
        http_options=gtypes.HttpOptions(
            timeout=gemini_config["timeout_ms"],
            retry_options=gtypes.HttpRetryOptions(
                attempts=gemini_config["max_attempts"]
            ),
        ),
    )

    gmo.md("**Gemini Client Initialized**")
    return (gemini_client,)


@app.cell
def _(
    gemini_config,
    gemini_client,
    gerrors,
    gtime,
    gtypes,
):
    def generate_gemini(
        user_prompt: str,
        system_prompt: str = "Bạn là một trợ lý AI.",
        schema=None,
    ):
        config = {
            "system_instruction": system_prompt,
            "max_output_tokens": gemini_config["max_output_tokens"],
            "thinking_config": gtypes.ThinkingConfig(
                thinking_level=gemini_config["thinking_level"],
                include_thoughts=False,
            ),
        }

        if schema is not None:
            config.update({
                "response_mime_type": "application/json",
                "response_json_schema": (
                    schema.model_json_schema()
                ),
            })

        started = gtime.perf_counter()

        try:
            response = gemini_client.models.generate_content(
                model=gemini_config["model"],
                contents=user_prompt,
                config=gtypes.GenerateContentConfig(
                    **config
                ),
            )

            latency = gtime.perf_counter() - started

            usage = response.usage_metadata

            input_tokens = getattr(
                usage, "prompt_token_count", None
            )

            output_tokens = getattr(
                usage, "candidates_token_count", None
            )

            thinking_tokens = getattr(
                usage, "thoughts_token_count", None
            )

            total_tokens = getattr(
                usage, "total_token_count", None
            )

            finish_reason = (
                response.candidates[0].finish_reason
                if response.candidates
                else None
            )

            return {
                "status": "ok",
                "response": response.text or "",
                "requested_model": gemini_config["model"],
                "actual_model": getattr(
                    response, "model_version", None
                ),
                "finish_reason": (
                    str(finish_reason)
                    if finish_reason is not None
                    else None
                ),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "thinking_tokens": thinking_tokens,
                "total_tokens": total_tokens,
                "latency_seconds": round(latency, 4),
                "tokens_per_second": (
                    round(output_tokens / latency, 2)
                    if output_tokens is not None
                    and latency > 0
                    else None
                ),
            }

        except gerrors.APIError as exc:
            return {
                "status": "error",
                "error_type": type(exc).__name__,
                "error_code": getattr(exc, "code", None),
                "response": None,
                "latency_seconds": round(
                    gtime.perf_counter() - started, 4
                ),
            }

        except Exception as exc:
            return {
                "status": "error",
                "error_type": type(exc).__name__,
                "response": None,
                "latency_seconds": round(
                    gtime.perf_counter() - started, 4
                ),
            }

    return (generate_gemini,)


@app.cell
def _(gmo):
    run_gemini_vietnamese = gmo.ui.run_button(
        label="Test Gemini Vietnamese Inference"
    )

    run_gemini_vietnamese
    return (run_gemini_vietnamese,)


@app.cell
def _(generate_gemini, gmo, run_gemini_vietnamese):
    gmo.stop(not run_gemini_vietnamese.value)

    gemini_vietnamese_result = generate_gemini(
        "Giải thích Retrieval-Augmented Generation "
        "bằng tiếng Việt trong 3 câu ngắn."
    )

    gemini_vietnamese_result
    return (gemini_vietnamese_result,)


@app.cell
def _(GBaseModel, GLiteral):
    class GeminiVerificationResult(GBaseModel):
        verdict: GLiteral[
            "SUPPORTED",
            "REFUTED",
            "NEI",
        ]

        explanation: str
        evidence_ids: list[str]


    GEMINI_VERIFICATION_PROMPT = """
    Bạn là hệ thống kiểm chứng phát biểu tiếng Việt.

    Chỉ sử dụng bằng chứng được cung cấp.

    Các nhãn:
    - SUPPORTED: bằng chứng hỗ trợ phát biểu.
    - REFUTED: bằng chứng bác bỏ phát biểu.
    - NEI: bằng chứng không đủ để kết luận.

    Không sử dụng kiến thức bên ngoài.
    Không tự tạo evidence ID.

    Nếu kết luận NEI, trả về evidence_ids rỗng.

    Giải thích ngắn bằng tiếng Việt.
    Chỉ trả về một JSON object hợp lệ.
    Không sử dụng Markdown.
    """


    gemini_smoke_cases = [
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
    return (
        GEMINI_VERIFICATION_PROMPT,
        GeminiVerificationResult,
        gemini_smoke_cases,
    )


@app.cell
def _(GEMINI_VERIFICATION_PROMPT, GeminiVerificationResult, generate_gemini):
    def verify_claim_gemini(claim, evidence):
        evidence_text = "\n".join(
            f"{eid}: {text}"
            for eid, text in evidence.items()
        )

        prompt = (
            f"Phát biểu: {claim}\n\n"
            f"Bằng chứng:\n{evidence_text}"
        )

        result = generate_gemini(
            user_prompt=prompt,
            system_prompt=GEMINI_VERIFICATION_PROMPT,
            schema=GeminiVerificationResult,
        )

        if result["status"] != "ok":
            return {
                **result,
                "validation_status": "FAIL",
                "parsed": None,
            }

        try:
            parsed = (
                GeminiVerificationResult
                .model_validate_json(result["response"])
            )

            if not set(parsed.evidence_ids).issubset(
                evidence
            ):
                raise ValueError("Invalid evidence IDs")

            if parsed.verdict == "NEI":
                if parsed.evidence_ids:
                    raise ValueError(
                        "Expected empty evidence IDs"
                    )

            elif not parsed.evidence_ids:
                raise ValueError(
                    "Missing supporting evidence IDs"
                )

            return {
                **result,
                "validation_status": "PASS",
                "parsed": parsed.model_dump(),
            }

        except ValueError as exc:
            return {
                **result,
                "validation_status": "FAIL",
                "error_type": type(exc).__name__,
                "parsed": None,
            }

    return (verify_claim_gemini,)


@app.cell
def _(gmo):
    run_gemini_smoke = gmo.ui.run_button(
        label="Run Gemini Fact Verification Smoke Test"
    )

    run_gemini_smoke
    return (run_gemini_smoke,)


@app.cell
def _(gemini_smoke_cases, gmo, gpd, run_gemini_smoke, verify_claim_gemini):
    gmo.stop(not run_gemini_smoke.value)

    gemini_smoke_results = []

    for _gcase in gemini_smoke_cases:
        _gresult = verify_claim_gemini(
            claim=_gcase["claim"],
            evidence=_gcase["evidence"],
        )

        _gparsed = _gresult["parsed"]

        _gpredicted = (
            _gparsed["verdict"]
            if _gparsed is not None
            else None
        )

        gemini_smoke_results.append({
            "id": _gcase["id"],
            "claim": _gcase["claim"],
            "evidence": _gcase["evidence"],
            "expected": _gcase["expected"],
            "predicted": _gpredicted,
            "correct": (
                _gpredicted == _gcase["expected"]
            ),
            **_gresult,
        })

        # Stop on API failures to avoid wasting quota.
        if _gresult["status"] == "error":
            break

    gemini_smoke_df = gpd.DataFrame(
        gemini_smoke_results
    )

    gmo.ui.table(
        gemini_smoke_df.reindex(
            columns=[
                "id",
                "expected",
                "predicted",
                "correct",
                "validation_status",
                "input_tokens",
                "output_tokens",
                "thinking_tokens",
                "latency_seconds",
                "error_code",
            ]
        )
    )
    return (gemini_smoke_results,)


@app.cell
def _(
    GDatetime,
    GEMINI_VERIFICATION_PROMPT,
    GTimezone,
    GeminiVerificationResult,
    gemini_config,
    gemini_environment,
    gemini_smoke_cases,
    gemini_smoke_results,
    gemini_vietnamese_result,
    gjson,
    gmo,
):
    gemini_report = {
        "phase": "1.4B.3",
        "timestamp": GDatetime.now(
            GTimezone.utc
        ).isoformat(),

        "environment": gemini_environment,

        "generation_config": gemini_config,

        "verification_prompt": (
            GEMINI_VERIFICATION_PROMPT
        ),

        "schema": (
            GeminiVerificationResult
            .model_json_schema()
        ),

        "vietnamese_test": (
            gemini_vietnamese_result
        ),

        "smoke_tests": gemini_smoke_results,

        "summary": {
            "expected_cases": len(
                gemini_smoke_cases
            ),

            "executed_cases": len(
                gemini_smoke_results
            ),

            "correct_cases": sum(
                row["correct"]
                for row in gemini_smoke_results
            ),

            "valid_json_cases": sum(
                row["validation_status"] == "PASS"
                for row in gemini_smoke_results
            ),

            "complete": (
                len(gemini_smoke_results)
                == len(gemini_smoke_cases)
            ),

            "all_passed": (
                gemini_vietnamese_result["status"]
                == "ok"
                and len(gemini_smoke_results)
                == len(gemini_smoke_cases)
                and all(
                    row["correct"]
                    and row["validation_status"] == "PASS"
                    for row in gemini_smoke_results
                )
            ),
        },
    }

    gemini_report_json = gjson.dumps(
        gemini_report,
        ensure_ascii=False,
        indent=2,
    )

    gmo.vstack([
        gmo.md(
            "## Gemini Smoke Test Report"
        ),

        gemini_report["summary"],

        gmo.download(
            data=gemini_report_json.encode("utf-8"),
            filename="gemini_development_smoke_" + GDatetime.now(GTimezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json",
            mimetype="application/json",
            label="Download Gemini Smoke Test Report",
        ),
    ])


if __name__ == "__main__":
    app.run()
