# Double-Blind Anonymity Audit — ICDSBS 2027 Submission

**Audit Status:** **PASSED** (`0` identifying strings or metadata leaks detected)

## Scanned Artifacts
- `BNPL_FL_Research/ICDSBS_2027_Submission/main.tex`
- `BNPL_FL_Research/ICDSBS_2027_Submission/references.bib`
- `BNPL_FL_Research/ICDSBS_2027_Submission/main.pdf` (Info dictionary + decompressed PDF content streams)
- `BNPL_FL_Research/ICDSBS_2027_Submission/figures/fig1_centralized_vs_fl_noniid.pdf`
- `BNPL_FL_Research/ICDSBS_2027_Submission/figures/fig2_tier1_tier2_sensitivity.pdf`

## Verification Checks
| Check | Scope | Result |
|---|---|---|
| Author block check | `main.tex` / `main.pdf` | Anonymous (`Anonymous Authors / Double-Blind Review Submission`) |
| No candidate placeholder check | `main.tex` / `main.pdf` | `0` occurrences of `Honours Research Candidate` |
| No personal usernames / local paths | TeX, BibTeX, PDF streams | `0` occurrences of local user identifiers or `/Users/` paths |
| No institutional / sponsor / repo leaks | TeX, BibTeX, PDF streams | `0` institutional names, emails, ORCIDs, GitHub URLs, or grant texts |
| PDF Metadata scrubbing | `main.pdf`, `fig1.pdf`, `fig2.pdf` | `/Author`, `/Creator`, `/Producer`, `/Subject`, `/CreationDate` empty/omitted via `\pdfinfoomitdate=1`, `\pdfsuppressptexinfo=-1`, empty `hyperref` fields, and matplotlib clean metadata |
