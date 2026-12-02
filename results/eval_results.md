# Evaluation results

Run at 2026-12-02T19:28:25+00:00 (UTC). Generation mode: **extractive**. Config: `{"embed_model": "BAAI/bge-small-en-v1.5", "chunk_words": 120, "chunk_overlap": 20, "top_k_for_generation": 4, "min_score": 0.5}`

## Summary

| Metric | Value |
|---|---|
| hit@1 | 0.9615 |
| hit@3 | 1.0 |
| hit@5 | 1.0 |
| mrr | 0.9808 |
| n_answerable | 26 |
| keyword_coverage_mean | 0.8397 |
| abstained_on_out_of_scope | 3/4 |

Metrics run: hit@k, mrr, keyword_coverage, abstention.
Skipped: llm_judge (correctness/faithfulness): no OPENAI_API_KEY set; ragas: not implemented in this repo.

## Per question

| id | expected source | rank | top-3 retrieved docs | keyword cov. |
|---|---|---|---|---|
| q01 | 01_returns_policy.md | 1 | 01_returns_policy.md, 16_eyewear_returns_adjustments.md, 02_shipping_policy.md | 1.00 |
| q02 | 01_returns_policy.md | 1 | 01_returns_policy.md, 16_eyewear_returns_adjustments.md, 02_shipping_policy.md | 1.00 |
| q03 | 02_shipping_policy.md | 2 | 01_returns_policy.md, 02_shipping_policy.md, 16_eyewear_returns_adjustments.md | 0.50 |
| q04 | 02_shipping_policy.md | 1 | 02_shipping_policy.md, 01_returns_policy.md, 16_eyewear_returns_adjustments.md | 1.00 |
| q05 | 03_fit_guide_tops.md | 1 | 03_fit_guide_tops.md, 08_catalog_oxford_shirt.md, 17_assistant_guidelines.md | 1.00 |
| q06 | 03_fit_guide_tops.md | 1 | 03_fit_guide_tops.md, 07_fabric_care.md, 08_catalog_oxford_shirt.md | 1.00 |
| q07 | 04_fit_guide_pants.md | 1 | 04_fit_guide_pants.md, 10_catalog_stretch_chino.md, 03_fit_guide_tops.md | 1.00 |
| q08 | 04_fit_guide_pants.md | 1 | 04_fit_guide_pants.md, 10_catalog_stretch_chino.md, 03_fit_guide_tops.md | 1.00 |
| q09 | 05_style_guide_capsule.md | 1 | 05_style_guide_capsule.md, 11_catalog_merino_sweater.md, 03_fit_guide_tops.md | 1.00 |
| q10 | 05_style_guide_capsule.md | 1 | 05_style_guide_capsule.md, 17_assistant_guidelines.md, 06_style_guide_occasions.md | 1.00 |
| q11 | 06_style_guide_occasions.md | 1 | 06_style_guide_occasions.md, 05_style_guide_capsule.md, 13_eyewear_fit_measurements.md | 1.00 |
| q12 | 06_style_guide_occasions.md | 1 | 06_style_guide_occasions.md, 08_catalog_oxford_shirt.md, 03_fit_guide_tops.md | 1.00 |
| q13 | 07_fabric_care.md | 1 | 07_fabric_care.md, 11_catalog_merino_sweater.md, 10_catalog_stretch_chino.md | 0.50 |
| q14 | 07_fabric_care.md | 1 | 07_fabric_care.md, 09_catalog_trail_jacket.md, 14_eyewear_lenses.md | 1.00 |
| q15 | 08_catalog_oxford_shirt.md | 1 | 08_catalog_oxford_shirt.md, 11_catalog_merino_sweater.md, 01_returns_policy.md | 1.00 |
| q16 | 09_catalog_trail_jacket.md | 1 | 09_catalog_trail_jacket.md, 07_fabric_care.md, 12_eyewear_frame_shapes.md | 1.00 |
| q17 | 10_catalog_stretch_chino.md | 1 | 10_catalog_stretch_chino.md, 11_catalog_merino_sweater.md, 06_style_guide_occasions.md | 1.00 |
| q18 | 11_catalog_merino_sweater.md | 1 | 11_catalog_merino_sweater.md, 07_fabric_care.md, 01_returns_policy.md | 1.00 |
| q19 | 12_eyewear_frame_shapes.md | 1 | 12_eyewear_frame_shapes.md, 13_eyewear_fit_measurements.md, 15_virtual_try_on.md | 0.00 |
| q20 | 13_eyewear_fit_measurements.md | 1 | 13_eyewear_fit_measurements.md, 15_virtual_try_on.md, 16_eyewear_returns_adjustments.md | 0.33 |
| q21 | 13_eyewear_fit_measurements.md | 1 | 13_eyewear_fit_measurements.md, 15_virtual_try_on.md, 14_eyewear_lenses.md | 0.50 |
| q22 | 14_eyewear_lenses.md | 1 | 14_eyewear_lenses.md, 12_eyewear_frame_shapes.md, 15_virtual_try_on.md | 1.00 |
| q23 | 15_virtual_try_on.md | 1 | 15_virtual_try_on.md, 16_eyewear_returns_adjustments.md, 13_eyewear_fit_measurements.md | 1.00 |
| q24 | 15_virtual_try_on.md | 1 | 15_virtual_try_on.md, 16_eyewear_returns_adjustments.md, 13_eyewear_fit_measurements.md | 0.00 |
| q25 | 16_eyewear_returns_adjustments.md | 1 | 16_eyewear_returns_adjustments.md, 15_virtual_try_on.md, 14_eyewear_lenses.md | 1.00 |
| q26 | 17_assistant_guidelines.md | 1 | 17_assistant_guidelines.md, 15_virtual_try_on.md, 12_eyewear_frame_shapes.md | 1.00 |

## Out-of-scope questions (should abstain)

| id | top cosine score | abstained |
|---|---|---|
| u01 | 0.422 | True |
| u02 | 0.494 | True |
| u03 | 0.412 | True |
| u04 | 0.590 | False |
