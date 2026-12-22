"""The title of a publication, the unit that a title-disjoint split assigns.

A publication is one volume of a work or one letter (sec:corpus), so volumes of
one title can share a scribe (sec:holdout). The title is the name after the
provider's running number, with a trailing number removed. The second corpus
names its documents <running number>_<genre>_<title><number>_<part>.
"""
import re


def title_71295(pub):
    m = re.match(r"^필사본_필사본_\d+[-_](.*)$", pub)
    assert m, f"unexpected primary publication name {pub!r}"
    return re.sub(r"[\d_\- ]+$", "", m.group(1))


def title_504(doc):
    m = re.match(r"^필사본_\d+_[^_]+_(.*?)\d*_\d+$", doc)
    assert m, f"unexpected second-corpus document name {doc!r}"
    return m.group(1)


TITLE_OF = {"71295": title_71295, "504": title_504}
