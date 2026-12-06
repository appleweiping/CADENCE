# CITATION_AUDIT (ACL2027)

- **Audit Skill**: `citation-audit`
- **Reviewer Model**: `gpt-6.2-astra` (`openai`, cross-family vs. `gemini-3.1-pro`)
- **Verdict**: **PASS** (`ALL_CITATIONS_VERIFIED`)
- **Generated At**: `2026-12-06T19:15:17Z`

## Summary

All 58 citation-key occurrences resolve to 29 bibliography entries, and every entry is cited. All 29 entries match the supplied offline evidence digest on title, ordered authors, and publication year, with zero unsupported references. The CVPR-only URL restriction does not apply to this ACL submission.

## Detailed Findings

## 1. Citation inventory

I checked the supplied `acl2027/main.tex` from the introduction through the appendix, including table rows and theorem text. It contains 48 `\cite` commands and 2 `\citet` commands. Expanding comma-separated arguments gives 58 key occurrences across 29 distinct keys.

## 2. Bibliography coverage

The 29 distinct citation keys match the 29 entries in `acl2027/references.bib`. There are zero missing citation keys, zero uncited bibliography entries, and zero duplicate bibliography keys.

## 3. Bibliographic record verification

For each key below, I compared the BibTeX title, ordered author list, and explicit `year` field with the same key in `verified_bibliographic_records`. I normalized BibTeX capitalization braces, surname-first formatting, and accented characters for comparison. All 29 entries have matching records and metadata in the supplied digest. The audit found zero fabricated references against that evidence. The `acien2021becaptcha` key contains `2021`, while its explicit publication year is `2022` in both sources.

| Entries checked | Keys with matching title, authors, and year |
|---|---|
| 7 | `yao2022webshop`, `deng2023mind2web`, `zhou2024webarena`, `hayati2026kolab`, `kim2024threads`, `le2025scholawrite`, `mooney2025coherent` |
| 8 | `wang2026fpagent`, `nilforushan2026darkagent`, `zhai2026abstainr1`, `sheng2024bbscore`, `zhang2025bbscorev2`, `jwa2026experienced`, `lugoloobi2026known`, `ali2026agentshield` |
| 9 | `fitts1954information`, `flash1985coordination`, `ledoit2004well`, `dhakal2018observations`, `ganin2016domain`, `khosla2020supervised`, `angelopoulos2023conformal`, `lee2018simple`, `liu2020energy` |
| 5 | `acien2021becaptcha`, `ho2020constructing`, `krishna2024fact`, `guo2017calibration`, `dhamija2018reducing` |

Seven additional records in the digest have no corresponding entry in `references.bib`. The uncited-entry count is based on `references.bib`.

## 4. Venue-specific URL check

The supplied `references.bib` contains 12 literal URLs, and `main.tex` contains zero. The zero-URL requirement applies only to `cvpr2027`, so these URLs do not affect the `acl2027` verdict.
