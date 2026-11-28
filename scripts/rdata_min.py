"""Minimal reader for R save() files (RDX2 / RDX3, XDR serialization).

Pure parsing of bytes into Python objects (no code is evaluated). Covers what plain data frames need:
atomic vectors, strings, lists, pairlists, attributes, factors, ALTREP compact sequences and wrappers.
"""
import bz2
import gzip
import lzma
import struct

import numpy as np
import pandas as pd

NA_INT = -2147483648


class Sym:
    def __init__(self, name):
        self.name = name


class RVec:
    def __init__(self, kind, data, attrs=None):
        self.kind, self.data, self.attrs = kind, data, attrs or {}


class _Reader:
    def __init__(self, b):
        self.b, self.p, self.refs = b, 0, []

    def i4(self):
        v = struct.unpack_from(">i", self.b, self.p)[0]
        self.p += 4
        return v

    def length(self):
        n = self.i4()
        if n == -1:
            hi, lo = self.i4(), self.i4()
            n = (hi << 32) + lo
        return n

    def attrs(self):
        a = self.item()
        return {k: v for k, v in a} if isinstance(a, list) else {}

    def item(self):
        flags = self.i4()
        t = flags & 0xFF
        has_attr, has_tag = bool(flags & 0x200), bool(flags & 0x400)
        if t == 254:
            return None
        if t in (253, 252, 251, 250, 242, 241):
            return ("special", t)
        if t == 255:
            idx = flags >> 8
            if idx == 0:
                idx = self.i4()
            return self.refs[idx - 1]
        if t == 1:
            s = Sym(self.item())
            self.refs.append(s)
            return s
        if t in (249, 248, 247):
            self.i4()
            o = ("namespace", [self.item() for _ in range(self.i4())])
            self.refs.append(o)
            return o
        if t == 4:
            self.i4()
            o = ("env",)
            self.refs.append(o)
            for _ in range(4):
                self.item()
            return o
        if t in (2, 3, 5, 6, 17):                                  # pairlist-like, read iteratively
            out = []
            while True:
                if has_attr:
                    self.item()
                tag = self.item() if has_tag else None
                out.append((tag.name if isinstance(tag, Sym) else None, self.item()))
                flags = self.i4()
                t2 = flags & 0xFF
                if t2 == 254:
                    break
                if t2 not in (2, 3, 5, 6, 17):
                    self.p -= 4
                    out.append(("__cdr__", self.item()))
                    break
                has_attr, has_tag = bool(flags & 0x200), bool(flags & 0x400)
            return out
        if t == 9:
            n = self.i4()
            if n == -1:
                return None
            s = self.b[self.p:self.p + n]
            self.p += n
            return s.decode("latin-1" if (flags >> 12) & 4 else "utf-8", errors="replace")
        if t == 238:                                               # ALTREP
            info, state, attr = self.item(), self.item(), self.item()
            cls = info[0][1].name if isinstance(info[0][1], Sym) else str(info[0][1])
            attrs = {k: v for k, v in attr} if isinstance(attr, list) else {}
            if cls in ("compact_intseq", "compact_realseq"):
                n, start, step = state.data
                d = start + step * np.arange(int(n))
                return RVec("int" if cls == "compact_intseq" else "real", d.astype(int if cls == "compact_intseq" else float), attrs)
            if cls == "deferred_string":
                src = state[0][1]
                return RVec("str", [None if (isinstance(v, float) and np.isnan(v)) else (str(int(v)) if float(v).is_integer() else repr(float(v)))
                                    for v in np.asarray(src.data, float)], attrs)
            if cls.startswith("wrap_"):
                x = state.data[0] if isinstance(state, RVec) else state[0][1]
                x.attrs.update(attrs)
                return x
            raise NotImplementedError(f"ALTREP class {cls}")
        if t in (10, 13):
            n = self.length()
            d = np.frombuffer(self.b, ">i4", n, self.p).astype(np.int64)
            self.p += 4 * n
            v = RVec("lgl" if t == 10 else "int", d)
        elif t == 14:
            n = self.length()
            d = np.frombuffer(self.b, ">f8", n, self.p).astype(float)
            self.p += 8 * n
            v = RVec("real", d)
        elif t == 15:
            n = self.length()
            d = np.frombuffer(self.b, ">c16", n, self.p)
            self.p += 16 * n
            v = RVec("cplx", d)
        elif t == 16:
            v = RVec("str", [self.item() for _ in range(self.length())])
        elif t in (19, 20):
            v = RVec("list", [self.item() for _ in range(self.length())])
        elif t == 24:
            n = self.length()
            v = RVec("raw", self.b[self.p:self.p + n])
            self.p += n
        elif t == 25:
            v = RVec("s4", None)
        else:
            raise NotImplementedError(f"SEXP type {t} at byte {self.p}")
        if has_attr:
            v.attrs = self.attrs()
        return v


def _column(v):
    if not isinstance(v, RVec):
        return v
    if v.kind == "int" and "levels" in v.attrs:
        lev = np.array(v.attrs["levels"].data, dtype=object)
        out = np.full(len(v.data), None, dtype=object)
        ok = v.data != NA_INT
        out[ok] = lev[v.data[ok] - 1]
        return out
    if v.kind in ("int", "lgl"):
        return np.where(v.data == NA_INT, np.nan, v.data.astype(float)) if (v.data == NA_INT).any() else v.data
    if v.kind == "str":
        return np.array(v.data, dtype=object)
    if v.kind == "list":
        return np.array([convert(x) for x in v.data], dtype=object)
    return v.data


def convert(v):
    """RVec -> pandas / numpy / list."""
    if not isinstance(v, RVec):
        return v
    cls = v.attrs.get("class")
    if v.kind == "list" and cls is not None and "data.frame" in cls.data:
        names = v.attrs["names"].data
        return pd.DataFrame({n: _column(c) for n, c in zip(names, v.data)})
    if v.kind == "list":
        names = v.attrs.get("names")
        vals = [convert(x) for x in v.data]
        return dict(zip(names.data, vals)) if names is not None else vals
    return _column(v)


def read_rdata(path):
    raw = open(path, "rb").read()
    for dec in (gzip.decompress, bz2.decompress, lzma.decompress, lambda b: b):
        try:
            b = dec(raw)
            if b[:3] == b"RDX":
                break
        except Exception:
            continue
    else:
        raise ValueError("not an R data file")
    r = _Reader(b)
    r.p = 5
    assert b[5:7] == b"X\n", "only the XDR format is supported"
    r.p = 7
    version = r.i4()
    r.i4(); r.i4()
    if version == 3:
        n = r.i4()
        r.p += n
    top = r.item()
    return {k: convert(v) for k, v in top}
