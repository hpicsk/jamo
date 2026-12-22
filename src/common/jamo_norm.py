"""Unicode normalization of `annotate` labels to featural jamo triples.

Implements sec:norm: map each label to a canonical
(choseong, jungseong, jongseong) decomposition over the conjoining
jamo space, so both modern and obsolete blocks reduce to a jamo triple.
Every downstream count depends on the precomposed and conjoining encodings
agreeing; the triple->block->triple round-trip in roundtrip_ok verifies that
over the released blocks, and gen_params publishes the failure count as
\\roundtripFailures (sec:norm).
"""

import unicodedata

from common.config import (CHO_RANGES, JUNG_RANGES, JONG_RANGES,
                    MODERN_CHO, MODERN_JUNG, MODERN_JONG,
                    FILLER_CHO, FILLER_JUNG)


def _in_ranges(cp, ranges):
    return any(lo <= cp <= hi for lo, hi in ranges)


def _is_jamo(cp):
    return _in_ranges(cp, CHO_RANGES + JUNG_RANGES + JONG_RANGES)


def decompose(annotate):
    """Return (category, L, V, T, nfd).

    category:
      'block'         — valid syllable block; (L, V, T) are codepoints, T may
                        be 0 for open syllables (LV pattern).
      'single_letter' — a bare jamo/compatibility letter, not a block.
      'junk'          — unnormalizable label (reported, never silently
                        dropped; the residue counted in sec:norm).
    """
    nfd = unicodedata.normalize("NFD", annotate)
    cps = [ord(c) for c in nfd]
    if len(cps) == 1 and (0x3130 <= cps[0] <= 0x318F or _is_jamo(cps[0])):
        return "single_letter", 0, 0, 0, nfd
    if not cps or not all(_is_jamo(cp) for cp in cps):
        return "junk", 0, 0, 0, nfd
    # Valid blocks are exactly L V (T?) — the only patterns attested in the
    # corpus (verified corpus-wide; sec:norm).
    slots = ["L" if _in_ranges(cp, CHO_RANGES) else
             "V" if _in_ranges(cp, JUNG_RANGES) else "T" for cp in cps]
    if slots == ["L", "V"]:
        return "block", cps[0], cps[1], 0, nfd
    if slots == ["L", "V", "T"]:
        return "block", cps[0], cps[1], cps[2], nfd
    return "junk", 0, 0, 0, nfd


def is_obsolete_triple(L, V, T):
    """True if any component jamo lies outside the modern inventory (sec:norm).

    The two Unicode fillers are excluded: they mark an absent slot rather than
    an obsolete letter, so a block written without an initial consonant is not
    obsolete on that ground alone.
    """
    if L != FILLER_CHO and not (MODERN_CHO[0] <= L <= MODERN_CHO[1]):
        return True
    if V != FILLER_JUNG and not (MODERN_JUNG[0] <= V <= MODERN_JUNG[1]):
        return True
    if T != 0 and not (MODERN_JONG[0] <= T <= MODERN_JONG[1]):
        return True
    return False


def roundtrip_ok(category, L, V, T):
    """Triple -> block -> triple fixed point (sec:norm).

    Recomposes the slot assignment into a block with NFC and decomposes it
    again, requiring the same triple back. This is the property the manuscript
    claims every count rests on: that the precomposed and conjoining encodings
    agree. It can fail -- on any block whose slot assignment is not recoverable
    from its own recomposition -- which the previous NFD(NFC(nfd)) form could
    not, since Unicode guarantees NFD(NFC(NFD(s))) == NFD(s) for every string
    and the argument was already NFD-normalized.

    Non-blocks carry no triple and are vacuously true; gen_params counts
    failures over blocks only, so they do not pad the denominator.
    """
    if category != "block":
        return True
    block = unicodedata.normalize("NFC",
                                  "".join(chr(cp) for cp in (L, V, T) if cp))
    cat2, L2, V2, T2, _ = decompose(block)
    return cat2 == "block" and (L2, V2, T2) == (L, V, T)


def base_letters(cp):
    """Base letters of a conjoining jamo, derived from its Unicode name —
    the shared featural embedding space of the featural-tying decoder
    (sec:recognizers).

    Hyphenated name parts are a cluster's letters (YO-I -> YO, I); a SSANG-
    ('double') part counts its letter twice. Modern composite vowels carry
    atomic Unicode names (WA, OE, YI) and are therefore treated as atomic
    letters; only hyphenated (obsolete) clusters and SSANG- doubles decompose.
    cp == 0 (open syllable, no jongseong) has no letters.
    """
    if cp == 0:
        return ()
    name = unicodedata.name(chr(cp))
    tokens = name.split()
    assert (len(tokens) == 3 and tokens[0] == "HANGUL"
            and tokens[1] in ("CHOSEONG", "JUNGSEONG", "JONGSEONG")), (
        f"U+{cp:04X} ({name}) is not a conjoining jamo")
    out = []
    for part in tokens[2].split("-"):
        if part.startswith("SSANG"):
            out += [part[len("SSANG"):]] * 2
        else:
            out.append(part)
    assert all(out), f"empty base letter in U+{cp:04X} ({name})"
    return tuple(out)


def obsolete_group(nfd):
    """The group of a block type (app:intervals): the name of its medial if
    the medial is obsolete, otherwise of its initial if that is obsolete,
    otherwise none."""
    def obsolete(c, ranges, modern, filler):
        return (_in_ranges(c, ranges) and c != filler
                and not modern[0] <= c <= modern[1])
    cps = [ord(ch) for ch in nfd]
    for ranges, modern, filler in ((JUNG_RANGES, MODERN_JUNG, FILLER_JUNG),
                                   (CHO_RANGES, MODERN_CHO, FILLER_CHO)):
        for c in cps:
            if obsolete(c, ranges, modern, filler):
                return unicodedata.name(chr(c))
    return "none"
