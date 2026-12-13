"""B1 closed-book prompt and structured inference."""

import hashlib
import json

from llm import DirectVerificationResult, InferenceResult, LLMClient

B1_PROMPT_VERSION = "b1_zero_shot_v1"
B1_USER_PROMPT_PREFIX = "Đánh giá phát biểu sau:\n"
B1_SYSTEM_PROMPT = """
Bạn là hệ thống kiểm chứng phát biểu tiếng Việt.

Hãy đánh giá phát biểu dựa trên kiến thức của bạn.
Không sử dụng công cụ tìm kiếm hoặc bằng chứng bên ngoài.

Chọn đúng một nhãn:

- SUPPORTED: Có đủ cơ sở để xác định phát biểu đúng.
- REFUTED: Có đủ cơ sở để xác định phát biểu sai.
- NEI: Không đủ cơ sở để xác định phát biểu đúng hay sai.

Không suy đoán khi thiếu thông tin.
Không bịa đặt nguồn hoặc trích dẫn.

Trả về đúng một JSON object gồm hai trường:
- verdict
- explanation

Giải thích ngắn gọn bằng tiếng Việt, tối đa hai câu.
Không sử dụng Markdown hoặc code fence.
""".strip()


def build_direct_prompt(claim: str) -> str:
    return B1_USER_PROMPT_PREFIX + json.dumps(claim, ensure_ascii=False)


def prompt_metadata() -> dict:
    return {
        "version": B1_PROMPT_VERSION,
        "system_prompt": B1_SYSTEM_PROMPT,
        "user_prompt_prefix": B1_USER_PROMPT_PREFIX,
        "schema": DirectVerificationResult.model_json_schema(),
    }


def prompt_fingerprint() -> str:
    serialized = json.dumps(prompt_metadata(), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def predict_direct(client: LLMClient, claim: str) -> InferenceResult:
    """Request one verdict from the claim alone and preserve the client's status."""
    return client.generate_structured(
        user_prompt=build_direct_prompt(claim),
        schema=DirectVerificationResult,
        system_prompt=B1_SYSTEM_PROMPT,
    )
