"""Read the text histograms emitted by storage_latency_stack.bt."""

import re


_HEADER = re.compile(r'@(\w+):')
_BOUND = r'(\d+)([kmgtpe]?)'
_BUCKET = re.compile(rf'\[{_BOUND}(?:,\s*{_BOUND}\)|\])\s+(\d+)\s+\|', re.I)
_SCALE = {suffix: 1024 ** power for power, suffix in enumerate(('', 'k', 'm', 'g', 't', 'p', 'e'))}


def parse_histograms(text):
    result = {}
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith('@'):
            header = _HEADER.fullmatch(line)
            current = header[1] if header else None
            if current is not None:
                result[current] = {'buckets': [], 'raw': []}
            continue
        if current is None or not line.startswith('['):
            continue

        match = _BUCKET.match(line)
        if match is None:
            if current in ('bssplit_read_kb', 'bssplit_write_kb'):
                raise ValueError(f"Unrecognized block-size bucket in @{current}: {line}")
            continue
        lo, lo_unit, hi, hi_unit, count = match.groups()
        count = int(count)
        low = int(lo) * _SCALE[lo_unit.lower()]
        high = int(hi) * _SCALE[hi_unit.lower()] if hi is not None else low + 1
        if current in ('bssplit_read_kb', 'bssplit_write_kb'):
            if high <= low:
                raise ValueError(f"Invalid block-size range in @{current}: {line}")
            if count and low == 0:
                raise ValueError(f"Cannot replay sub-KiB block sizes from @{current}: {line}")
        result[current]['buckets'].append({'range_us': [low, high], 'count': count})
        result[current]['raw'].append(raw.rstrip())
    return result
