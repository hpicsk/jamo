"""Expand the manuscript's \\input files into one .tex for submission.

The Springer Nature template asks for the manuscript as a single .tex document.
The source is deliberately split instead: every experimental number reaches the
prose through a macro in params_generated.tex, and every result table through a
generated body in tables/, which is what keeps hand-typed numbers out of the
paper. Flattening at submission satisfies the template without giving that up,
so main.tex stays the working source and the flat file is a build product like
the PDF.

Also inlines the .bbl, since bibtex output is a generated file the reader of a
single .tex cannot resolve either.

Run from the repository root:  python src/paper/flatten_tex.py
Writes paper/submission.tex from paper/main.tex.
"""
import os
import re

PAPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper")
SRC = os.path.join(PAPER, "main.tex")
OUT = os.path.join(PAPER, "submission.tex")

# \input{x} and \include{x}, but not a commented-out one. TeX supplies the .tex
# extension when the argument has none, so this does the same. The whole line is
# matched, not just the command: what shares the line with an \input has to stay
# welded to the inlined body. "\resizebox{\textwidth}{!}{\input{...}}" closes its
# brace there and a table body is followed by the row's "\\", and either one
# pushed onto a separate marker line would be read as part of a comment.
INPUT = re.compile(r"^([^%\n]*?)\\(?:input|include)\{([^}]+)\}(.*)$", re.M)
# \bibliography{x} is replaced by the .bbl bibtex already produced for it.
BIB = re.compile(r"^([^%\n]*?)\\bibliography\{([^}]+)\}", re.M)


def read(rel):
    path = os.path.join(PAPER, rel)
    if not os.path.splitext(path)[1]:
        path += ".tex"
    if not os.path.exists(path):
        raise SystemExit(f"flatten: {SRC} inputs {rel}, which is not on disk")
    with open(path, encoding="utf-8") as f:
        return f.read().rstrip("\n")


def expand(text, depth=0):
    if depth > 8:
        raise SystemExit("flatten: \\input nested more than 8 deep, likely a cycle")

    def sub(m):
        prefix, rel, suffix = m.group(1), m.group(2), m.group(3)
        body = expand(read(rel), depth + 1)
        if body.rsplit("\n", 1)[-1].lstrip().startswith("%"):
            # A comment as the body's last line would swallow the suffix.
            body += "\n"
        return (f"% --- begin {rel} ---\n{prefix}{body}{suffix}\n"
                f"% --- end {rel} ---")

    return INPUT.sub(sub, text)


def main():
    text = expand(open(SRC, encoding="utf-8").read())

    bbl = os.path.join(PAPER, "main.bbl")
    if not os.path.exists(bbl):
        raise SystemExit("flatten: no main.bbl; run latexmk in paper/ first")
    with open(bbl, encoding="utf-8") as f:
        entries = f.read().rstrip("\n")
    text = BIB.sub(lambda m: f"% --- begin main.bbl ---\n{entries}\n"
                             f"% --- end main.bbl ---", text)

    # An \input surviving the pass would silently drop content from the file
    # that is compiled elsewhere, so fail rather than write a truncated
    # manuscript.
    leftover = INPUT.search(text)
    if leftover:
        raise SystemExit(f"flatten: unexpanded {leftover.group(0).strip()}")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {OUT} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
