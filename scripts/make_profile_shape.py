#!/usr/bin/env python3
"""Write a Strata expert-cache profile (data/expert-profile.bin format) for a shape make_profile.py cannot express.

Format (engine/include/strata/core/expert_cache.hpp::read_expert_profile, tools/make_profile.py::write_profile):
  b"STRP" + <5I (version, n_layers, n_expert, want, n_ranked) + n_ranked * <HH (layer, expert)
  + n_layers * n_expert * <i (that pair's rank, -1 = unranked)
Ranking = admission order into the VRAM tier.  Without routing traces the order is the fill order
(interleaved across layers); --dump-routing traces refine it later.
"""
import struct, argparse
ap = argparse.ArgumentParser()
ap.add_argument("--n-layer", type=int, required=True)
ap.add_argument("--n-expert", type=int, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
NL, NE = a.n_layer, a.n_expert
ranked = [(l, e) for e in range(NE) for l in range(NL)]
table = [[-1] * NE for _ in range(NL)]
for slot, (l, e) in enumerate(ranked):
    table[l][e] = slot
with open(a.out, "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, NL, NE, len(ranked), len(ranked)))
    for l, e in ranked:
        f.write(struct.pack("<HH", l, e))
    for l in range(NL):
        f.write(struct.pack("<%di" % NE, *table[l]))
# round trip
blob = open(a.out, "rb").read()
assert blob[:4] == b"STRP"
ver, nl, ne, want, n = struct.unpack_from("<5I", blob, 4)
assert (nl, ne, n) == (NL, NE, NL * NE)
assert struct.unpack_from("<HH", blob, 24) == ranked[0]
print(f"wrote {a.out}: {nl}x{ne}, {n} ranked pairs, {len(blob)} bytes")