# Manuscript — Block-Dependent Attention on Obsolete-Jamo Hangul

IJDAR manuscript for the obsolete-jamo compositional-recognition study. The
paper reports an ablation that fixes the slot-attention decoder's attention
maps, a comparison of six output stages on unseen obsolete block types,
repeated on a second corpus (AI Hub Old Hangul OCR) and with three times longer
training, and transfer from printed and synthetic training. An appendix lists
the ported designs, and the Limitations report a page-level character detector.

## Build

```
latexmk            # reads .latexmkrc -> pdflatex + bibtex
```

Class is the Springer Nature article template, `sn-jnl`, in the two-column
`iicol` form the IJDAR text-formatting instruction names, with the `sn-basic`
reference style in its `Numbered` form for the square-bracket citations the
same instructions require. `sn-jnl.cls` and `sn-basic.bst` are committed beside
the source so the manuscript builds without a site-wide template install. The
class supplies the page geometry, `hyperref` and `natbib`, so the preamble
loads none of them.

Engine is **pdflatex** with `cjk-ko` (Nanum Myeongjo Type1) for Korean. This
environment has neither `xelatex` nor a working `luaotfload`, so `fontspec` is
unavailable. Nanum Type1 renders modern syllables and compatibility jamo but has
no conjoining-jamo (U+11xx) subfont, so obsolete jamo are named/romanized in
prose rather than shown as conjoining glyphs (for example the cluster vowel is
written "yu-i", not the glyph). A camera-ready build with `xelatex`/`lualatex`
and a Korean OpenType font (Noto Serif CJK KR, UnBatang) can restore the
conjoining glyphs.

## Parameter discipline

Every experimental number is a macro, never hand-typed in prose.

- `params_generated.tex` — scalar `\newcommand`s, **auto-generated**. Do not edit.
- `tables/*.tex` — result-table row bodies, **auto-generated**. Do not edit.
- `params_manual.tex` — what no artifact in this repository can pin: the
  provider's declared totals for the dataset, and numbers a cited paper
  reports. Hand-edited, reviewed in PRs. A design constant fixed in
  `src/common/config.py` is not one of these: the generator reads the constant
  and the prose follows it.

Both files carry population markers. A `% POPULATION:` line opens a block, a
`% POP:` line overrides it for one macro, and the names resolve against the
`% DECLARE:` lines at the head of `params_generated.tex`, which give each
population the set it was measured over and the noun the prose uses for one
member. `../test_assertions.py` reads those lines back, so a macro measured
over one set and printed beside another set's noun fails there.

Regenerate the first two from the results JSONs and the character table:

```
../ $ python src/paper/gen_params.py
```

Each generated value mirrors an assertion in `../test_assertions.py`, so the
generator and the claim-tests agree by construction. After regenerating, run
`../test_assertions.py` and rebuild.

## Files

| File | Role |
|------|------|
| `main.tex` | manuscript source |
| `sn-jnl.cls` | Springer Nature article class, from the IJDAR template package |
| `sn-basic.bst` | Springer Nature basic reference style, same package |
| `params_generated.tex` | generated scalar macros (do not edit) |
| `params_manual.tex` | manual macros (provider totals, cited-paper numbers) |
| `tables/` | generated table row bodies |
| `references.bib` | bibliography |
| `submission.tex` | flattened single-file manuscript, **generated**, gitignored |

## Before submission

The source is already in the journal's class, so what follows is what the IJDAR
instructions ask for outside it.

- **Author contributions and competing interests go through the submission
  interface.** Only the interface copy reaches the published version, so the
  Declarations section here does not substitute for it.
- **Biographical summary.** 50 to 100 words plus a passport-size black-and-white
  photograph, per author. Neither is in this source.
- **ORCID.** The title-page instruction takes a 16-digit ORCID. The class
  defines `\orcid{<url>}`, but it renders `Orcidlogo.eps`, which the template
  package does not ship, so `main.tex` draws each author's ORCID logo, linked to
  the identifier, with the `orcidlink` package and prints the identifier beside
  it.
- **Cover letter.** It has to state the relationship to any related conference
  paper, and to justify the length if the manuscript passes 20 pages.
- **One source file.** The Springer template asks for a single `.tex` document,
  which the `\input` split deliberately breaks so that generated numbers stay
  out of prose. Build the flat file instead of flattening by hand:

  ```
  ../ $ cd paper && latexmk            # main.bbl has to exist first
  ../ $ python src/paper/flatten_tex.py
  ```

  That writes `paper/submission.tex`, which inlines every `\input` and the
  `.bbl` and compiles standalone against `sn-jnl.cls` and `sn-basic.bst` to the
  same PDF. It is gitignored for the same reason `main.pdf` is: a tracked second
  copy of the manuscript is a copy to drift against. Submit it with the figure
  files, which the template wants attached separately rather than embedded.
- `references.bib` has no outstanding `TODO(paper-sync)`, and every entry is a
  published or accepted work, which is the reference-list instruction. Entries
  with a registered DOI carry it, as the same instruction asks; the five without
  one are conference papers whose publishers register none (`adamw`,
  `slotattention`, `transformer`, `clip`) and the Unicode standard.
  `grapheme_hangul` is an accepted ECCV 2022 workshop paper whose workshop
  published no proceedings, so its DOI resolves to the authors' arXiv deposit.
- The Declarations cite `https://github.com/hpicsk/jamo` for the derived split
  and unseen-combination lists and for the training and evaluation code. That repository is
  public but empty as of this commit, so both sentences describe an intended
  release, not a current one. Push before the manuscript goes out.
