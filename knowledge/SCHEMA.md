# Health library schema

The rules for the health library: what goes in it, how pages are written and checked, and how a page gets reviewed. The model that writes pages follows `src/inquiry/prompts/library_page.md`. The code in `src/inquiry/library/` enforces the checks below.

## Layers

| Layer | Where | Who changes it |
|---|---|---|
| Sources | `sources/medlineplus/<topic id>.json` | `snapshot` only, from NLM's health-topics XML. Never hand-edited. |
| Plan | `topics.json` | People: which pages exist and which topics each is written from. |
| Pages | `wiki/<page id>.md` | `build` writes them. Reviewers may correct wording, keeping the format. |
| Index and log | `wiki/index.md`, `wiki/log.md` | `build` and `index` regenerate the index. The log is append-only. |

## Sources

- English MedlinePlus health topic summaries only. They are public domain. The linked "site" resources, drug monographs (ASHP) and images are copyrighted, so they are never stored or rewritten.
- Each source file keeps the summary as plain text, its SHA-256, the snapshot date, other names, groups, related topics, and the agency credit line.
- Pages say the information is from MedlinePlus.gov (NLM's reuse request).
- MyHealthfinder content must be shown unaltered, so it never becomes a source here. Screenings and vaccines by age stay with the `get_preventive_checklist` tool.

## Pages

- One page per plan entry, with front matter: `id`, `title`, `summary`, `category`, `sources` (id, title, url, sha256), `snapshot`, `built`, `model`, `prompt` (version of the writing prompt), `dropped` (points the checks left out), `reviewed_by`.
- Sections use only these headings, in this order: Overview, Types, How they differ, Causes and risk factors, Symptoms, Tests and diagnosis, Treatment, Living with it, Prevention, When to get medical help.
- A section holds 1 to 8 points. A point is one or two sentences, at most 60 words, ending in footnote markers.
- Each footnote quotes its source word for word: `[^n]: [Topic](https://medlineplus.gov/...): "exact words"`.
- "See also" links other pages as `[[page-id|Title]]`. Then a Sources list with credits, then the footnotes.

## Checks

`build` and `lint` share these checks:

1. **Quote:** every quote's words appear in the cited source in the same order, with nothing in between. Case, punctuation and line breaks are ignored, so a bullet list quoted as "a, b, c" still matches. A quote is at least 3 words, with no ellipsis.
2. **Numbers:** every number in a point appears in that point's quotes.
3. **Doses:** no point gives an amount of a medicine (for example "200 mg" or "2 tablets"). Lab units like "mg/dL" are allowed.
4. **Shape:** known headings in template order, at most 8 points per section, a summary of at most 30 words with no numbers, and see-also links only to real pages.

When a draft fails, `build` sends one rewrite request listing the problems, each misquote with the closest passage from the source. If a Symptoms or When to get medical help point would still be lost, it sends a second rewrite. Points that still fail are dropped, never kept, and recorded in `dropped` and the log. A page whose `prompt` is older than the current prompt is rebuilt by the next `build`. Pages that fail on model errors get two more passes, two minutes apart.

`lint` also reports:
- **Error:** a source missing from the snapshot, or an index that is out of date.
- **Warning:**
  - a page whose source changed since it was built (stale: rebuild it, and until then the app should search MedlinePlus live instead);
  - a page written with an older prompt;
  - a page that lost points from a safety section (rebuild it, or fix it by hand, before use);
  - a planned page not built yet, a page nothing links to, and pages still unreviewed.

## What the checks can't catch

A quote proves the source says something close by. It doesn't prove the point says the same thing. A point can still overstate, merge two facts wrongly, or drop a caveat. That's why review exists.

## Review

A clinician reads each page next to its sources and checks that every point says what its quotes say, with no missing caveats, no advice beyond the sources, and nothing alarming or falsely reassuring. They then set `reviewed_by: <name>, <date>` in the front matter. Until the app reads the library, unreviewed pages are fine for evals. Production use should serve only reviewed, non-stale pages.

## Not in the library

- Patient data of any kind, including answers from conversations. Unlike Karpathy's pattern, good answers are not filed back as pages: a page comes only from sources, through review.
- Doses, diagnoses, and advice to start, stop or change a medicine.
