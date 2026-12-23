# Phase 1.6.7 — Source-only diagnostic results

Ngày 23/12/2026 (UTC+7). **Technical evidence independently replayed; researcher approved closure of Phase 1.6.7 on 23/12/2026 subject to the qualifications documented below. Closure commit is pending researcher action.** This is a preliminary balanced development pilot, not the formal test benchmark.

## Experimental contract and provenance

- Frozen experiment `source_only_dev_pilot_v1`, same 30 dev records (10 per official label) as matched Qwen B2; pinned ViWikiFC revision `0089cbaac1a58458893b11c5cc067c4a37843f8c`.
- Qwen3-8B pinned revision `b968826d9c46dd6066d109eabc6255188de91218`, CUDA BF16, frozen B2 evidence-grounded prompt and generation settings; one attempt per record. B2 received retrieved top-5 context; source-only receives the single dataset-associated sentence with neutral ID E1. No gold verdict or gold source identifier in model input.
- Protocol SHA-256 `2626fa31d01c06ec5573205c231dd1c25f509a4de7cbca027dbebf08ff63be4a`. Source mapping SHA-256 `416e666e1574fddb2fd179c915b597eb19e60066ae4a288af773fbbd0ebb3fb1`; task payload SHA-256 `c4dfb5f8ac5677396b73b31e49a67fd1a63a2e6896fc3cbbc57c5c95c19970c3`.
- Recorded snapshot commit `7f58aa81df1fe2140a1c6e279d738038992381e3`, archive SHA-256 `668b222370fff73f23538a00526a7d404afad6c50c43cac25a1d7d55f64f6090`. Local in-memory reconstruction of that Git archive matches exactly; all 27 session source file hashes verified. The exported matched parent journal had 242 additional CR bytes (297235 instead of 296993 bytes); reversal of CRLF normalization reproduces its exact frozen SHA-256 `4f25d0c49680e6f516fc129d48c36501abcf17680b41f1455c2d2c2f579c991c`. This explains the Molab size error. Restored bytes are the original parent journal, not a regenerated or edited result. Exact path-specific `-text` rules added locally; commit required before future Git archive exports benefit.
- User-supplied results ZIP SHA-256 `b7b892ce268eecf165d6602ad6048ad7d2f5c63fcc28708ef69396e87da6b2c3`, 17179 bytes. Imported without modification to [artifact directory](../../experiments/results/error_analysis/source_only_dev_pilot_v1/).

| File | Bytes | SHA-256 |
|---|---:|---|
| execution.jsonl | 61789 | `a8c4295bed55686add4538e1eebc15cf8b7d73f1557be9d856181fe0f5a7af79` |
| report.json | 17778 | `4b0f554a4fe09dbe3e87ce1652b98711cb5596247dbc65880645dfcf9f6817d5` |
| manifest.json | 2131 | `d8a080376258ce05da9f550586fb929ce884a57be057dd7a30f756283e1406ff` |

61 checksummed journal events: one session, 30 starts and 30 terminals. Offline replay with the pinned cached dataset and blocked network/retrieval validates the saved classification, reliability, resource and paired outcomes. No live inference, retrieval or label changes during local review.

## Results against frozen official gold

| Qwen condition | Planned | Valid | Correct | Correct / planned | Valid-only macro-F1 |
|---|---:|---:|---:|---:|---:|
| B2 (BM25 top-5, recorded) | 30 | 30 | 23 | 76.67% | 0.757691 |
| Source-only (one associated sentence) | 30 | 30 | 21 | 70.00% | 0.685567 |

Both valid-only accuracies equal correct/planned because all records are valid. Source-only is 6.67 percentage points lower in observed accuracy.

| Official label | Support | B2 correct | Source-only correct | Source-only recall |
|---|---:|---:|---:|---:|
| SUPPORTED | 10 | 10 | 10 | 1.00 |
| REFUTED | 10 | 7 | 6 | 0.60 |
| NEI | 10 | 6 | 5 | 0.50 |

Confusion matrices (rows actual, columns predicted; SUPPORTED, REFUTED, NEI):

| Method | SUPPORTED row | REFUTED row | NEI row |
|---|---|---|---|
| B2 | 10, 0, 0 | 1, 7, 2 | 2, 2, 6 |
| Source-only | 10, 0, 0 | 1, 6, 3 | 2, 3, 5 |

| Paired official outcomes | Claims |
|---|---:|
| Both correct | 19 |
| Source-only correct, B2 wrong | 2 |
| B2 correct, source-only wrong | 4 |
| Neither correct | 5 |

Six discordant pairs; exact two-sided McNemar p=0.6875 (descriptive only; low power, no superiority/equivalence claim). Source-only used 30 generation calls, zero retrieval calls, 10728 input tokens, 1885 output tokens, 12613 total, mean generation latency approximately 1.153 s, p95 approximately 1.413 s. Recorded run-specific measurements, not controlled latency comparisons.

## Semantic review — 12 selected cases, not a representative sample

Selection: all 9 source-only wrong and all 7 B2 wrong (5 overlap, 11 unique), plus one B2 source-miss correct case. Official verdicts remain frozen. Eight cases have previous researcher B2-context judgments in E7; source-only interpretations below are additional draft observations. The researcher confirmed the four new case assessments with refinements on 23/12/2026, based on the summary table rather than a direct reading of the full claim/evidence. The exact replayed claim, associated source, B2 context and model explanations are provided in the appendix for audit. Earlier E7 annotations remain unchanged; source-only extensions to those cases are analytical observations, not new independent human labels. “Correct” means agreement with the official label, not evidence sufficiency.

| Record | Official gold | Source-only | B2 | Observation |
|---|---|---|---|---|
| dev:1253 | REFUTED | SUPPORTED | SUPPORTED | S3555 identifies forest animals, not marine organisms. Both overlook the changed attribute; clear contradiction. |
| dev:723 | REFUTED | NEI | NEI | S2093 mentions mainly rainforests and mangroves, but does not establish an exhaustive taxonomy; “chủ yếu”, loại/kiểu rừng ambiguous. Prior researcher considers NEI defensible. |
| dev:1105 | NEI | REFUTED | REFUTED | S3206 says quantum mechanics can solve classical-physics problems; sufficiency does not establish or negate necessity. Both infer contradiction without evidence. |
| dev:354 | REFUTED | NEI | NEI | S2357 is total 2010 population, not Han population at a specified time. Prior researcher considers NEI defensible. |
| dev:1016 | NEI | REFUTED | REFUTED | S0764 confirms the nodes but lacks numerical orbital inclination. Both treat missing evidence as negation, including in their stated explanations. |
| dev:532 | NEI | NEI | SUPPORTED | Associated source S3624 lacks the specific geological relation; B2 rank-1 S3626 provides it directly. Prior researcher finds B2 SUPPORTED defensible under retrieved-context evaluation. Gold source is rank 3, not rank 1. |
| dev:239 | NEI | NEI | SUPPORTED | S0743 describes new ideas; S0963 describes new physics consistent with known laws, not proving a known theory. B2 semantic relation mismatch; NEI defensible. |
| dev:1872 | NEI | NEI | NEI | S1128 absent from B2 top five; ambiguous referent and missing citizen/future benefit even in associated source. Both gold-correct; not proof of adequate retrieval or sound explanation. |
| dev:939 | NEI | SUPPORTED | NEI | **Partial support read as full support (researcher confirmed).** S3364 supports praise and shrine but not location/time; quoted title differs (“hùng” omitted in claim). Evidence does not substantiate the whole claim; NEI is defensible (quote-level ambiguity). |
| dev:997 | REFUTED | NEI | REFUTED | **Disputed gold (researcher adjustment).** S3662 establishes some purchases in the 1990s, not timing of an immediate rejection. S0551 describes a refusal in B2 context, contrary to B2 explanation that there is no such information. Direction and time of transaction are unclear; source-only NEI defensible, and gold-matching B2 justification questionable. Preserve official scoring; exclude this case from semantic B2 wins and report separate post-hoc sensitivity. |
| dev:854 | NEI | REFUTED | NEI | **Missing evidence read as contradiction (researcher confirmed).** S0042 supports 2010 census/top 20 cities only; 2001 independence is unaddressed, not contradicted by supplied evidence. The reviewer notes a possible background-knowledge route (Borneo is an island, not a sovereign country); such external factual information is outside the frozen prompt's permitted evidence. No claim that the model actually used background knowledge can be established from the explanation. NEI is defensible under the evidence-only standard. |
| dev:200 | NEI | SUPPORTED | NEI | **Partial support read as full support (researcher confirmed); secondary tag: quantifier mismatch (many vs all).** S3792 says many sites have dated plaques, not all visited sites; leader-image clause only evidenced separately by S0873 in B2. NEI is defensible. |

The four B2-only **official gold agreements** are dev:939, dev:997, dev:854 and dev:200. For semantic interpretation, dev:997 belongs to the disputed-gold group rather than the three remaining candidate B2-only correct cases. These three are not proven retrieval-caused improvements. Dev:854's B2 context contains mostly unrelated census sentences; B2 may have reached NEI via different processing rather than useful additional evidence. Source-only-only official successes are dev:532 and dev:239; the former illustrates evidence scope/label ambiguity, not necessarily harmful retrieval.

Within the four new illustrations, the primary taxonomy is: partial support read as full support = 2 (dev:939, dev:200; quantifier mismatch is a secondary tag on dev:200, not an extra case); missing evidence read as contradiction = 1 (dev:854); disputed gold = 1 (dev:997). These counts apply only to those four selected cases, not the corpus or even the entire pilot. The hypothesis that source-only makes overly strong judgments needs further testing; context quantity, content and different verifier processing are confounded.

## Post-hoc sensitivity — exclude only disputed dev:997

This researcher-requested comparison is exploratory and does not change the official 30-claim report, sample, journal, protocol, gold, or denominator for the primary analysis. It removes one official REFUTED case that B2 matched and source-only did not. The remaining 29 are not balanced (10 SUPPORTED, 9 REFUTED, 10 NEI); do not interpret this single-case removal as comprehensive correction for other label ambiguities.

| Metric | All 30 (official) | Excluding dev:997 (post-hoc, n=29) |
|---|---:|---:|
| B2 correct / planned | 23/30 (76.67%) | 22/29 (75.86%) |
| Source-only correct / planned | 21/30 (70.00%) | 21/29 (72.41%) |
| B2 minus source-only accuracy | +6.67 pp | +3.45 pp |
| B2 macro-F1 | 0.757691 | 0.747371 |
| Source-only macro-F1 | 0.685567 | 0.708156 |
| Both correct | 19 | 19 |
| Source-only correct only | 2 | 2 |
| B2 correct only | 4 | 3 |
| Neither correct | 5 | 5 |
| Exact two-sided McNemar p | 0.6875 | 1.0000 |

All predictions remain valid. Macro-F1 uses SUPPORTED, REFUTED and NEI in both views. Excluding dev:997 weakens the observed difference; neither view establishes superiority or equivalence. Other discussed ambiguous labels (e.g. dev:723, dev:354, dev:532) are deliberately neither removed nor relabeled here. The sensitivity analysis cannot establish a semantic winner for the complete 30.

## Evidence scope and scientific implications

- 29/30 B2 source hits (22 at rank 1, 7 at ranks 2–5), yet seven label errors all occur with a source hit. Source hit is an observational retrieval metric, not completeness.
- Both methods miss the same five official labels; three have explicit verifier reasoning discrepancies (attribute, necessary/sufficient, missing evidence as contradiction), while two have previously disputed labels. Do not call all five verifier failures.
- Single dataset-associated source is not an oracle upper bound: it can be incomplete or merely topical. One sentence vs top-five context changes both information amount and content; the observed two-claim difference cannot isolate BM25 quality or contextual causality.
- NEI reasoning, compound claim coverage, strict attribute/quantifier checks, and contradiction vs absence are concrete targets. A dependency-aware retrieval method is not established as necessary by this dataset or pilot. Validate requirement decomposition/coverage and matched budget controls before claiming improvements.
- Keep official scoring unchanged; preserve human judgments as separate annotations. Structural citation validity is not semantic grounding. The actual shared `b2_evidence_grounded_v1` frozen system prompt explicitly says: “Chỉ sử dụng thông tin trong các bằng chứng được cung cấp làm cơ sở thực tế để kiểm chứng phát biểu. Không bổ sung dữ kiện từ kiến thức bên ngoài.” Thus both runs are intended to use only supplied evidence as their factual basis. Reasoning from that evidence is permitted; supplying absent facts is not. This is the review standard for dev:854 and dev:354, not a verified assertion about the dataset annotators' rules or the model's hidden process. A factual claim might be false in the world but still NEI under the supplied-evidence scope. Verify official dataset annotation guidelines before formal evaluation; report any distinction between gold-label agreement and evidence-grounded semantic assessment.
- Researcher approved closing this preliminary diagnostic with the above refinements and limitations. This closes the research milestone's deliverables, not a full benchmark or all scientific questions. Four new cases reviewed via summaries (full text supplied below); previous eight E7 human judgments retained, additional source-only observations remain analyst interpretations. No additional Molab execution is required; no new inference authorized by this review. Researcher performs the scoped closure commit/export personally. Continue Phase 2/3 prototyping separately.

## Closure verification

- 23/12/2026: local command `pytest -q -p no:cacheprovider .ai-bridge/test_phase167_results_replay.py`, exit 0, 4 passed in 18.84 s, 4 existing Pandas4Warning in matched_protocol.py. The audit also recomputed the 29-record accuracy, paired counts and macro-F1 directly from the verified record-level table using fixed label order and scikit-learn; all assertions passed. The local audit harness is untracked and not part of the proposed result commit. To reproduce sensitivity, replay E1–E12 and filter only `record_id != "dev:997"` from the aligned `source_only_review` dataframe; count both methods' correct flags and compute macro-F1 against the same retained official labels. Do not overwrite the original report.
- Original three result artifact hashes, exact reconstructed archive, all recorded source fingerprints, frozen parent journal and four prospective Git filters checked again. No new inference, network retrieval, protocol/label/artifact edits, stage or commit. Full suite was not rerun for these documentation-only updates; earlier full-suite results are historical. Exact earlier original Molab cell export remains unavailable; local functional replay, not byte identity of the notebook, is verified.

## Appendix — actual claim and evidence for the four new illustrations

Verbatim from the offline record-level replay of the frozen protocol, pinned dataset and recorded journal. In source-only input the associated text is presented as E1, not its corpus ID. Reviewer confirmation was based on the earlier summaries; this appendix allows direct inspection without further inference.

### dev:939

**Claim:** Vua Lý Nam Đế khen Bà Triệu là người trung dũng, sai lập miếu thờ tại Hậu Lộc, Thanh Hóa và phong Bà là: "Bậc chính anh liệt tài trinh nhất phu nhân" vào thế kỷ 6.

**Associated source (S3364, E1 in source-only):** Về sau vua Lý Nam Đế (tức Lý Bí) khen Bà Triệu là người trung dũng, sai lập miếu thờ, phong là: "Bậc chính anh liệt hùng tài trinh nhất phu nhân".

**Official gold:** NEI

**Source-only (SUPPORTED):** Bằng chứng xác nhận vua Lý Nam Đế khen Bà Triệu là người trung dũng, lập miếu thờ và phong danh hiệu tương tự như trong phát biểu.

**B2 (NEI):** Bằng chứng xác nhận vua Lý Nam Đế khen Bà Triệu và lập miếu thờ, nhưng không đề cập cụ thể thời gian là thế kỷ 6. Không có bằng chứng xác nhận thời gian phong tặng chính xác.

B2 recorded retrieval top-5:

- Rank 1 (S3364): Về sau vua Lý Nam Đế (tức Lý Bí) khen Bà Triệu là người trung dũng, sai lập miếu thờ, phong là: "Bậc chính anh liệt hùng tài trinh nhất phu nhân".
- Rank 2 (S2973): Tên của bà được đặt cho một số địa danh tại tỉnh Thanh Hóa như huyện Triệu Sơn (từ năm 1964) và xã Triệu Lộc (thuộc huyện Hậu Lộc, từ năm 1954).
- Rank 3 (S0095): Bà Triệu (chữ Hán: 趙婆), còn được gọi là Triệu Ẩu (趙嫗, "bà Triệu"), Triệu Trinh Nương (趙貞娘), Triệu Thị Trinh (趙氏貞), Triệu Quốc Trinh (8 tháng 11 năm 226 – 4 tháng 4 năm 248), là một trong những vị anh hùng dân tộc trong lịch sử Việt Nam.
- Rank 4 (S2386): Theo tài liệu "Thần Nữ Linh Ứng Truyện", bà sinh năm 1799 tại huyện Đại Lộc, tỉnh Quảng Nam.
- Rank 5 (S3692): Để ghi nhớ công ơn bà, cư dân trong vùng lập đền thờ "Lăng Bà" và được triều đình phong tặng sắc phong "Thần Nữ Linh Ứng-Nguyễn Thị Đẳng Thần".

### dev:200

**Claim:** Hình ảnh hai vị lãnh tụ Kim Nhật Thành và Kim Chính Nhật trải dài khắp mảnh đất Triều Tiên và những địa danh mà hai lãnh tụ đi qua đều được ghi chép lại ngày tháng bằng các bia biển bêtông lớn tại nơi ấy.

**Associated source (S3792, E1 in source-only):** Ở nhiều địa danh hay những thiết chế lớn đều có bia biển rất lớn bằng bêtông ghi lại ngày tháng lãnh tụ từng ghé thăm.

**Official gold:** NEI

**Source-only (SUPPORTED):** Bằng chứng cho thấy các bia biển bêtông lớn ghi lại ngày tháng lãnh tụ từng ghé thăm, hỗ trợ phát biểu về việc hình ảnh hai vị lãnh tụ được ghi chép lại tại các địa danh.

**B2 (NEI):** Các bằng chứng xác nhận hình ảnh lãnh tụ xuất hiện khắp nơi và có bia biển ghi ngày tháng, nhưng không đủ để xác nhận rằng hình ảnh hai lãnh tụ trải dài khắp mảnh đất Triều Tiên và các địa danh họ đi qua đều có bia biển bêtông.

B2 recorded retrieval top-5:

- Rank 1 (S0873): Hình ảnh và dấu ấn hai vị lãnh tụ Kim Nhật Thành và Kim Chính Nhật hiện diện khắp nơi trên đất nước.
- Rank 2 (S3792): Ở nhiều địa danh hay những thiết chế lớn đều có bia biển rất lớn bằng bêtông ghi lại ngày tháng lãnh tụ từng ghé thăm.
- Rank 3 (S0570): Có một sự sùng bái cá nhân rộng rãi đối với Kim Nhật Thành và Kim Chính Nhật, và đa số văn học, âm nhạc đại chúng, nhà hát, phim ảnh ở Triều Tiên đều là để ca ngợi hai lãnh đạo, mặt khác nhiều tác phẩm cũng ca ngợi sự đi lên của xã hội mới, tình yêu thương giữa nhân dân và lãnh đạo... Ở Triều Tiên, mọi người đều xem hai vị lãnh tụ Kim Nhật Thành và Kim Chính Nhật còn sống nên chỉ được phép viếng lãnh tụ bằng bó hoa và lẵng hoa.
- Rank 4 (S2585): Triều Tiên do Kim Nhật Thành (Kim Il-sung) lãnh đạo trong vai trò Bí thư thứ nhất Đảng Lao động Triều Tiên và Chủ tịch Ủy ban Quốc phòng Triều Tiên từ năm 1948 tới khi ông chết ngày 8 tháng 7 năm 1994.
- Rank 5 (S3639): Đặc biệt là ở các quảng trường, ảnh lãnh tụ được treo ở vị trí trang trọng nhất giữa các kiến trúc chính.

### dev:854

**Claim:** Borneo được độc lập vào năm 2001 và theo cuộc điều tra nhân khẩu của Malaysia và Indonesia vào năm 2010 cho biết 20 thành phố lớn nhất Borneo dựa theo dân số.

**Associated source (S0042, E1 in source-only):** 20 thành phố lớn nhất Borneo dựa theo dân số, điều tra nhân khẩu năm 2010 của Indonesia và điều tra nhân khẩu năm 2010 của Malaysia.

**Official gold:** NEI

**Source-only (REFUTED):** Bằng chứng cho thấy cuộc điều tra nhân khẩu năm 2010 của Indonesia và Malaysia, nhưng không xác nhận Borneo độc lập vào năm 2001.

**B2 (NEI):** Bằng chứng không cung cấp thông tin về việc Borneo được độc lập vào năm 2001. Chỉ có thông tin về điều tra nhân khẩu năm 2010 liên quan đến Borneo.

B2 recorded retrieval top-5:

- Rank 1 (S0042): 20 thành phố lớn nhất Borneo dựa theo dân số, điều tra nhân khẩu năm 2010 của Indonesia và điều tra nhân khẩu năm 2010 của Malaysia.
- Rank 2 (S2357): Theo kết quả điều tra nhân khẩu toàn quốc năm 2010, dân số nước Cộng hòa Nhân dân Trung Hoa là 1.370.536.875.
- Rank 3 (S1067): Kết quả điều tra nhân khẩu vào năm 2013 cho thấy nam giới chiếm 51,27% tổng dân số.
- Rank 4 (S0731): Dữ liệu từ điều tra nhân khẩu năm 2010 cho thấy rằng tổng tỷ suất sinh là khoảng 1,4.
- Rank 5 (S2399): Theo điều tra nhân khẩu năm 2010, tỷ suất giới tính khi sinh là 118,06 nam/100 nữ, cao hơn mức thông thường là khoảng 105 nam/100 nữ.

### dev:997

**Claim:** Nga đã ngay lập tức từ chối việc mua bán vũ khí quân sự của Trung Quốc.

**Associated source (S3662, E1 in source-only):** Đến những năm 1990 thì Trung Quốc bắt đầu sao chép quy mô lớn các vũ khí hiện đại mua được từ Nga.

**Official gold:** REFUTED

**Source-only (NEI):** Bằng chứng không cung cấp thông tin về việc Nga từ chối mua bán vũ khí với Trung Quốc, mà chỉ đề cập đến việc Trung Quốc sao chép vũ khí từ Nga.

**B2 (REFUTED):** Bằng chứng cho thấy Nga từ chối hợp tác công nghệ với Trung Quốc, nhưng không có thông tin xác nhận Nga từ chối bán vũ khí cho Trung Quốc. Thay vào đó, Trung Quốc mua vũ khí từ Nga và các nguồn khác.

B2 recorded retrieval top-5:

- Rank 1 (S0551): Còn khi Nga từ chối bán các loại vũ khí của mình thì Trung Quốc chuyển sang mua của Ukraina vốn cũng sở hữu nhiều loại vũ khí hiện đại từ thời Liên Xô.
- Rank 2 (S0612): Cũng như Trung Quốc bắt đầu sao chép những vũ khí mà mình mua được từ phương Tây nhưng không nhiều do các nước phương Tây thận trọng hơn trong việc mua bán vũ khí với Trung Quốc cũng như bị cấm vận vũ khí vào năm 1989.
- Rank 3 (S3662): Đến những năm 1990 thì Trung Quốc bắt đầu sao chép quy mô lớn các vũ khí hiện đại mua được từ Nga.
- Rank 4 (S0837): Hiện tại thì Trung Quốc đang tích cực sao chép các loại vũ khí của phương Tây mua được từ Israel.
- Rank 5 (S2442): Thêm vào đó, mọi lời đề nghị sử dụng các nghiên cứu công nghệ cao từ phía Trung Quốc đều bị Nga từ chối thẳng thừng nhưng Nga lại sẵn lòng bán cho các đối thủ của Trung Quốc trong khu vực.
