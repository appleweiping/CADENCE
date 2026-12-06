# CITATION_AUDIT (CVPR2027)

- **Audit Skill**: `citation-audit`
- **Reviewer Model**: `gpt-6.2-astra` (`openai`, cross-family vs. `gemini-3.1-pro`)
- **Verdict**: **PASS** (`ALL_CITATIONS_VERIFIED`)
- **Generated At**: `2026-12-06T19:09:44Z`

## Summary

The 49 citation key occurrences in `main.tex` resolve to 28 distinct BibTeX entries, each supported by a verified digest record with matching author, year, and title metadata at the level of detail supplied. The offline audit found zero missing keys, uncited bibliography entries, or references unsupported by the digest. Both supplied source files contain zero URLs.

## Detailed Findings

## Scope and citation inventory

I audited the supplied `cvpr2027/main.tex` and `cvpr2027/references.bib` against the digest’s `verified_bibliographic_records`. The source contains 43 `\cite` commands and zero `\citet` commands. Splitting comma-separated citation groups yields 49 key occurrences across 28 distinct keys.

## Key coverage and bibliographic verification

All 28 cited keys resolve to exactly one BibTeX entry and one verified digest record. Every BibTeX entry is cited at least once. The table records the occurrence count and the result of comparing the ordered author list, year field, and title for each key.

| Citation key | Occurrences | Authors, year, and title |
| --- | ---: | --- |
| `zhou2024webarena` | 1 | Match |
| `xie2024osworld` | 1 | Match to the author list provided in the digest |
| `koh2024visualwebarena` | 1 | Match |
| `hayati2026kolab` | 1 | Match |
| `wang2026fpagent` | 5 | Match |
| `ali2026agentshield` | 3 | Match |
| `nilforushan2026darkagent` | 2 | Match |
| `acien2021becaptcha` | 2 | Match, with publication year 2022 |
| `lugoloobi2026known` | 5 | Match |
| `sheng2024bbscore` | 2 | Match |
| `zhang2025bbscorev2` | 3 | Match |
| `kim2024threads` | 4 | Match |
| `le2025scholawrite` | 1 | Match to the 2025 preprint record |
| `jwa2026experienced` | 1 | Match |
| `fitts1954information` | 2 | Match |
| `flash1985coordination` | 2 | Match |
| `ledoit2004well` | 1 | Match |
| `dhakal2018observations` | 1 | Match |
| `ganin2016domain` | 1 | Match |
| `khosla2020supervised` | 1 | Match |
| `angelopoulos2023conformal` | 2 | Match |
| `lee2018simple` | 1 | Match |
| `liu2020energy` | 1 | Match |
| `ho2020constructing` | 1 | Match |
| `krishna2024fact` | 1 | Match |
| `yao2022webshop` | 1 | Match |
| `guo2017calibration` | 1 | Match |
| `dhamija2018reducing` | 1 | Match |

The comparison accounted for BibTeX title-protection braces, surname-first author syntax, and TeX diacritics. For `xie2024osworld`, the ten named authors match in order, and BibTeX’s `and others` corresponds to the digest’s `et al.`. For `acien2021becaptcha`, the `year` field and verified publication record both give 2022. The eight digest records outside the manuscript’s citation set have no corresponding entries in the supplied bibliography. The audit found zero missing keys, zero uncited BibTeX entries, zero unsupported references, and zero author, year, or title mismatches at the level of detail supplied by the digest.

## CVPR 2027 URL check

I found zero URLs in `main.tex` and zero URLs in `references.bib`, including no explicit URL commands, hyperlink destinations, or BibTeX `url` fields. The bare DOI and arXiv strings are bibliographic identifiers. The `hyperref` package declaration supplies no URL.
