# B1 historical pilot recovery

Recovered from the user-uploaded TXT artifacts in this conversation. The five file contents are copied byte-for-byte; only filenames are changed to JSON/JSONL. Original Gemini and Qwen report filenames are inferred from the corresponding references/timestamp suffix (Gemini from previous_report; Qwen from predictions_file). Original resume export filename was not available; descriptive recovered name used. No new inference, repairs or changes to historical metadata. No claim of byte identity with the unretained Molab downloads.

## Files (SHA-256 of recovered bytes)
- `experiments/results/b1/gemini/b1_gemini_dev_20261213T073956860076Z.json` — `d88c7fc8098a46128de97dc11c753e9fbb07bacf3cb47f6c82ad379cf83c42f6` (5232 bytes)
- `experiments/results/b1/gemini/b1_gemini_predictions_20261213T073956860076Z.jsonl` — `67b7559b1135611baa95fe92a8c034902063e4d397ecd55cc8cd588c82c6222c` (14155 bytes)
- `experiments/results/b1/gemini/b1_gemini_resume_recovered.json` — `a8cb781dac869ff60e11bc23c3f04250dd1af5f4752ac69753560fcd69b0ff6b` (17969 bytes)
- `experiments/results/b1/qwen/b1_qwen_dev_20261213T085335345309Z.json` — `e022de7884600eb5ff2711d76f8bcd6128802e21cd5240d2621121252fba3e85` (5538 bytes)
- `experiments/results/b1/qwen/b1_qwen_predictions_20261213T085335345309Z.jsonl` — `e9f37613e506a4f49de9893b218a16798c16d390adcc5b5b070a98c2695b582d` (30518 bytes)

## Checks
- Gemini: 16 initial attempts + 15 resume attempts; 30 unique valid predictions and one HTTP 429 at dev:1715, preserved.
- Qwen: 30 attempts, 29 valid predictions, one invalid JSON at dev:532, preserved.
- Ordered IDs and report fingerprints match; prompt SHA-256 recomputed from both original report payloads; valid raw responses match parsed values; original session usage totals match predictions.
- Source provenance remains unknown as recorded. Pilot content hash and gold-based metrics have not been independently recomputed here. Historical artifacts only; do not mix with the new backbone configuration.
