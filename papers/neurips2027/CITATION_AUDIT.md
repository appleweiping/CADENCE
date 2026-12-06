# CITATION_AUDIT (NEURIPS2027)

- **Audit Skill**: `citation-audit`
- **Reviewer Model**: `gpt-6.2-astra` (`openai`, cross-family vs. `gemini-3.1-pro`)
- **Verdict**: **PASS** (`ALL_CITATIONS_VERIFIED`)
- **Generated At**: `2026-12-06T20:27:10Z`

## Summary

All 72 citation-key occurrences resolve to 34 distinct bibliography entries, with zero missing keys and zero uncited entries. Every entry matches the supplied verification digest on title, year, and authors to the extent listed; no fabricated references were detected. The CVPR-only URL restriction does not apply to this NeurIPS submission.

## Detailed Findings

## Scope
Audited the supplied `neurips2027/main.tex` and `neurips2027/references.bib` offline against the evidence digest’s `verified_bibliographic_records`. The digest was the verification source; no new live lookups were performed.

## 1. Citation extraction
Scanned the full TeX source, including table rows, appendices, and the checklist. Splitting comma-separated arguments yielded 72 key occurrences across 62 commands (61 `\cite` and 1 `\citet`), representing 34 distinct keys.

## 2. Key coverage and metadata
The 34 distinct manuscript keys exactly match the 34 BibTeX entry keys: **0 missing keys, 0 uncited entries, and 0 duplicate definitions**. All 34 entries match the digest on title, year, and author order, after normalizing BibTeX name order, case-protection braces, and diacritic transliteration. For `xie2024osworld`, the ten listed names match in order and BibTeX `and others` corresponds to the digest’s `et al.`; the digest does not enumerate the remaining authors. The `2021` in the key `acien2021becaptcha` is only a key label; the actual `year` field is 2022 and matches the verified record.

**Verified keys, grouped by first use:**
- Introduction (15): `zhou2024webarena`, `xie2024osworld`, `koh2024visualwebarena`, `hayati2026kolab`, `wang2026fpagent`, `ali2026agentshield`, `nilforushan2026darkagent`, `acien2021becaptcha`, `lugoloobi2026known`, `sheng2024bbscore`, `zhang2025bbscorev2`, `kim2024threads`, `le2025scholawrite`, `jwa2026experienced`, `zhai2026abstainr1`.
- Method (14): `fitts1954information`, `flash1985coordination`, `oksendal2003stochastic`, `ledoit2004well`, `dhakal2018observations`, `arjovsky2019invariant`, `creager2021environment`, `gretton2005measuring`, `ganin2016domain`, `khosla2020supervised`, `lee2018simple`, `liu2020energy`, `angelopoulos2023conformal`, `killick2012optimal`.
- Experiments (5): `ho2020constructing`, `krishna2024fact`, `yao2022webshop`, `dhamija2018reducing`, `guo2017calibration`.

The appendices and checklist introduce no additional keys. The digest-only records `mooney2025coherent` and `deng2023mind2web` are not bibliography entries and therefore do not count as uncited entries. **No fabricated or unsupported references were detected against the supplied evidence.**

## 3. URL rule
The supplied `references.bib` contains 11 URL fields, and `main.tex` contains no literal URLs. The zero-URL requirement applies only to `cvpr2027`, so these bibliography URLs do not affect the `neurips2027` result.
