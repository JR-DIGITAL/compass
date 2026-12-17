"""C3-o fix (2026-10-30): the OlmoEarth cache key (238 characters with the mirror
fingerprint) made the spill folder name 259 characters, over the 255-byte limit."""

from __future__ import annotations

import aef_yearwindow_sweep as sweep


def test_short_name_keeps_short_and_hashes_long():
    assert sweep._short_name("abc", 200) == "abc"
    long_a = "k" * 238 + "a"
    long_b = "k" * 238 + "b"
    sa, sb = sweep._short_name(long_a, 200), sweep._short_name(long_b, 200)
    assert len(sa) == len(sb) == 200
    assert sa != sb  # the hash tells keys apart that share the kept prefix
    assert sa == sweep._short_name(long_a, 200)  # stable across calls
    assert len(f"{sa}.spill-workstation-4194304") < 255
    assert len(sweep._short_name("x" * 300 + ".npz", 230) + ".bad-20261030_111600") < 255
