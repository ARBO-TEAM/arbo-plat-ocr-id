"""Indonesian License Plate Post-Processor (Position-Aware OCR Fixer).
Format: [1-2 letters] [1-4 digits] [0-3 letters], e.g. "B 1234 XYZ", "AB 890 CD".
"""
import re

TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}

VALID_PREFIXES = {
    "A", "AA", "AB", "AD", "AE", "AG", "B", "BA", "BB", "BD", "BE", "BG", "BH",
    "BK", "BL", "BM", "BN", "BP", "D", "DA", "DB", "DC", "DD", "DE", "DG", "DH",
    "DK", "DL", "DM", "DN", "DP", "DR", "DS", "DT", "E", "EA", "EB", "ED", "F",
    "G", "H", "K", "KH", "KT", "KU", "L", "M", "N", "P", "PA", "PB", "R", "S",
    "T", "W", "Z",
}


def _fix_letters(s: str) -> str:
    return "".join(TO_LETTER.get(c, c) for c in s)


def _fix_digits(s: str) -> str:
    return "".join(TO_DIGIT.get(c, c) for c in s)


def normalize_plate(raw: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9 ]", "", raw.upper()).strip()
    compact = cleaned.replace(" ", "")
    if not compact:
        return ""

    # Case 1: Already has 3 space-separated tokens -> fix each block directly
    parts = cleaned.split()
    if len(parts) == 3 and 1 <= len(parts[0]) <= 2 and 1 <= len(parts[1]) <= 4 and 1 <= len(parts[2]) <= 3:
        p0 = _fix_letters(parts[0])
        p1 = _fix_digits(parts[1])
        p2 = _fix_letters(parts[2])
        if p1.isdigit():
            return f"{p0} {p1} {p2}"

    # Case 2: No spaces or messy spaces -> segment by prefix + digits + suffix
    prefix = ""
    rest = compact
    if len(compact) >= 4:
        raw2, raw1 = compact[:2], compact[:1]
        if raw2.isalpha() and raw2 in VALID_PREFIXES and _fix_digits(compact[2:3]).isdigit():
            prefix, rest = raw2, compact[2:]
        elif raw1.isalpha() and raw1 in VALID_PREFIXES and compact[1:2].isdigit():
            prefix, rest = raw1, compact[1:]
        else:
            cand2 = _fix_letters(raw2)
            cand1 = _fix_letters(raw1)
            if cand2 in VALID_PREFIXES and _fix_digits(compact[2:3]).isdigit():
                prefix, rest = cand2, compact[2:]
            elif cand1 in VALID_PREFIXES and _fix_digits(compact[1:2]).isdigit():
                prefix, rest = cand1, compact[1:]

    if prefix:
        m = re.match(r"^([0-9]{1,4})([A-Z]{0,3})$", rest)
        if m:
            return f"{prefix} {m.group(1)} {m.group(2)}".strip()
        m = re.match(r"^([0-9OQDILZASGTB]{1,4})([A-Z0-9]{0,3})$", rest)
        if m:
            num = _fix_digits(m.group(1))
            suf = _fix_letters(m.group(2))
            if num.isdigit():
                return f"{prefix} {num} {suf}".strip()

    # Fallback: collapse multiple spaces
    return re.sub(r"\s+", " ", cleaned)


if __name__ == "__main__":
    import sys
    for arg in sys.argv[1:]:
        print(f"{arg!r} -> {normalize_plate(arg)!r}")
