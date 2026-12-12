"""Builds the arXiv draft PDF from the exported manuscript markdown. python3 build.py"""
import re, subprocess, pathlib
s = pathlib.Path("src.md").read_text(encoding="utf-8")
def sec(a, b=None):
    i = s.index(a); j = s.index(b, i) if b else len(s); return s[i:j]
title = s.splitlines()[0].lstrip("# ").strip()
abstract = sec("## Abstract", "## Introduction").replace("## Abstract", "").strip()
body = sec("## Introduction", "## Figure captions")
caps = sec("## Figure captions", "## Statements")
statements = sec("## Statements", "## References")
refs = sec("## References", "## Supplementary material")
supp = sec("## Supplementary material", "## Before submission").replace("## Supplementary material","").strip()
# figures: caption paragraphs -> figure environments
figs = []
for m in re.finditer(r"\*\*(Figure (\d)\. .*?)\*\* (.*?) File: `([^`]+)`\.", caps, flags=re.S):
    head, n, text, fn = m.groups()
    figs.append((int(n), f"![**{head}** {text.strip()}]({fn}){{width=100%}}\n"))
assert len(figs) == 4, len(figs)
fig_md = "\n\n".join(f for _, f in sorted(figs))
refs = re.sub(r"^Titles, authors and venues.*\n", "", refs, flags=re.M)
abstract = re.sub(r"\(osf\.io/e9zcf\)", "(https://osf.io/e9zcf)", abstract)
main = "\n\n".join([body.strip(), "## Figures\n\n" + fig_md, statements.strip(), refs.strip(),
                    "\\clearpage\n\n## Supplementary material\n\n" + supp])
# 40 character hashes in code spans: allow line breaks
main = re.sub(r"`([0-9a-f]{40})`", r"`\\texttt{\\seqsplit{\1}}`{=latex}", main)
main = re.sub(r"\| ([0-9a-f]{64}) \|", r"| `{\\scriptsize\\texttt{\\seqsplit{\1}}}`{=latex} |", main)
meta = f"""---
title: "{title}"
author:
  - Karl Swanson, DO, MSc
date: "Independent Researcher, Port Richey, Florida, USA. Draft of December 12, 2026."
abstract: |
{chr(10).join('  ' + l for l in abstract.splitlines())}
geometry: margin=1in
fontsize: 10.5pt
linkcolor: blue
urlcolor: blue
colorlinks: true
header-includes:
  - \\usepackage{{seqsplit}}
  - \\usepackage{{xurl}}
  - \\usepackage{{float}}
  - \\floatplacement{{figure}}{{H}}
  - \\usepackage{{caption}}
  - \\captionsetup{{font=small,labelformat=empty}}
  - \\renewcommand{{\\arraystretch}}{{1.15}}
---

"""
pathlib.Path("paper.md").write_text(meta + main, encoding="utf-8")
r = subprocess.run(["pandoc", "paper.md", "-o", "paper.tex", "--standalone", "--pdf-engine=xelatex", "--from", "markdown+pipe_tables+raw_attribute"], capture_output=True, text=True)
print(r.stderr[-1500:])
for _ in range(2):
    r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], capture_output=True, text=True)
print(r.stdout[-600:] if r.returncode else "xelatex ok")
