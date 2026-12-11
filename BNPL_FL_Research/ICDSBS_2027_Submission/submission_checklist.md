# ICDSBS 2027 Submission Compliance Checklist

**Compiled Manuscript:** `main.pdf` (**5 pages**, IEEE two-column `IEEEtran.cls` V1.8b, `IEEEtran.bst` V1.14)

| Requirement | Status | Verification Evidence |
|---|---|---|
| Official IEEE Conference Template | PASS | `IEEEtran.cls` V1.8b (`\documentclass[conference]{IEEEtran}`), unmodified fonts, margins, column widths, and spacing |
| Strictly 4–5 Pages Limit | PASS | Clean rebuild produced **5 pages** (`301,900` bytes); `0` overfull boxes, `0` LaTeX errors |
| Concise Abstract (120–160 words) | PASS | Structured abstract (`~135–148` tokens/words) covering problem, datasets, methods, 360+120 runs, and key findings |
| Double-Blind Anonymity | PASS | Verified in `anonymity_audit.md`: no names, affiliations, emails, ORCIDs, repo URLs, local paths, or author PDF metadata |
| References (IEEE numbered, 10–15 entries, 100% cited) | PASS | **`14`** verified entries cited (`100%` match between `references.bib` and `main.aux`); `0` BibTeX warnings (`Done.`) |
| Bibliography Verification Note | PASS | `Wang et al. (2024)` (Decision Support Systems, DOI `10.1016/j.dss.2023.114084`, co-authored by J. Xiao) cited as verified financial-FL reference; unverified `Xiao et al. (2026)` omitted to avoid fabricated metadata |
| Dataset A Synthetic Disclosure | PASS | Explicitly stated as synthetic Kaggle dataset (`10,345` rows, `17` cols, `39.05%` default) with undocumented target generation and `+0.0524` CV AUC leakage removed (`10` audited predictors / `22` dims) |
| Dataset B Cross-Domain Framing | PASS | Explicitly framed as historical Taiwanese credit-card benchmark (`30,000` rows, `23` predictors, `22.12%` default), never merged with BNPL or used to claim commercial BNPL performance |
| Pre-Specified vs. Exploratory Separation | PASS | `360`-run pre-specified primary matrix strictly separated from `120` exploratory $K=5$ supplementary runs (Tier 1 & Tier 2) |
| Non-Overstated Statistics & Dependencies | PASS | Quantity-skew-only reported as *no statistically significant degradation detected*; Tier 1 `2x2` interaction explicitly noted non-significant ($p_{\text{Holm}}\ge 0.0879$); UCI LR Tier 2 AUC noted non-significant under Holm ($p_{\text{Holm}}=0.0586$); pooled coordinator validation disclosed; Nadeau–Bengio labeled exploratory |
| Visual PDF Inspection | PASS | All `5` pages and both figures inspected directly via rendered output; zero overlap, zero clipping, balanced final page |

## Pre-Upload Reminder for Author
- Before uploading `main.pdf` to Microsoft CMT (`https://cmt3.research.microsoft.com/ICDSBS2027`), verify any CMT submission-form AI-assisted writing / GenAI disclosure checkbox against IEEE and ICDSBS 2027 author instructions.
- Original 33-page manuscript (`BNPL_FL_Research/manuscript/`), datasets, and experimental CSVs remain completely untouched.
