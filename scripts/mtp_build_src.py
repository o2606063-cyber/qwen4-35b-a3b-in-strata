#!/usr/bin/env python3
"""Build the HF-style BF16 src dir (mtp_pack.py input) from the Q8_0 MTP GGUF.

Naming/layout comes from llama.cpp conversion/qwen4exp.py (the inverse of what it produced) and
src/models/qwen4exp.cpp (the shapes).
"""
import hashlib, json, os, struct, sys
import numpy as np

SRC = "/home/yu/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf"
OUT = "/home/yu/work/qwen4/mtp/src"
os.makedirs(OUT, exist_ok=True)
MAGIC = 0x46554747
SCALAR = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

def parse(path):
    f = open(path, 'rb')
    assert struct.unpack('<I', f.read(4))[0] == MAGIC
    ver = struct.unpack('<I', f.read(4))[0]
    nt = struct.unpack('<Q', f.read(8))[0]
    nkv = struct.unpack('<Q', f.read(8))[0]
    al = 32
    def rdstr():
        n = struct.unpack('<Q', f.read(8))[0]; return f.read(n)
    for _ in range(nkv):
        k = rdstr().decode(); vt = struct.unpack('<I', f.read(4))[0]
        if vt == 8:
            v = rdstr()
            if k == 'general.alignment': al = struct.unpack('<I', v)[0]
        elif vt == 9:
            at = struct.unpack('<I', f.read(4))[0]; ac = struct.unpack('<Q', f.read(8))[0]
            if at == 8:
                for _ in range(ac): f.seek(struct.unpack('<Q', f.read(8))[0], 1)
            else: f.seek(SCALAR[at] * ac, 1)
        else: f.seek(SCALAR[vt], 1)
    ti = []
    for _ in range(nt):
        name = rdstr().decode()
        nd = struct.unpack('<I', f.read(4))[0]
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        tt = struct.unpack('<I', f.read(4))[0]
        off = struct.unpack('<Q', f.read(8))[0]
        ti.append(dict(name=name, dims=dims, type=tt, off=off))
    ti_end = f.tell()
    ds = (ti_end + al - 1)//al*al
    f.close()
    return dict(tensors=ti, data_start=ds)

def raw_of(fh, t, ds, nbytes):
    fh.seek(ds + t['off']); return fh.read(nbytes)

def ne_bytes(t):
    ne0 = t['dims'][0]
    if t['type'] == 0:   return 4
    if t['type'] == 30:  return 2
    if t['type'] == 8:   return None
    return None

def dequant(t, raw):
    """-> float32 array with ggml dims reversed into torch [out, in, ...] order."""
    d = t['dims']
    if t['type'] == 0:                      # F32
        a = np.frombuffer(raw, '<f4').astype(np.float32)
    elif t['type'] == 30:                   # BF16
        u = np.frombuffer(raw, '<u2').astype(np.uint32)
        a = (u << 16).view(np.float32)
    elif t['type'] == 8:                    # Q8_0: 34 B per 32 values along ne0
        ne0 = d[0]; rows = int(np.prod(d[1:])) if len(d) > 1 else 1
        b = np.frombuffer(raw, np.uint8).reshape(rows, ne0 // 32, 34)
        sc = b[:, :, 0:2].copy().view('<f2').reshape(rows, ne0 // 32).astype(np.float32)
        q = b[:, :, 2:34].copy().view(np.int8).astype(np.float32)
        a = (q * sc[:, :, None]).reshape(rows, ne0)
        return a                      # already [out, in]
    else:
        raise SystemExit("unsupported type %d for %s" % (t['type'], t['name']))
    a = a.reshape(list(reversed(d)))   # ggml [ne0,ne1,..] -> [.., ne1, ne0] = torch
    return a

def bf16(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + 0x7FFF + lsb) >> 16).astype(np.uint16)

def main():
    m = parse(SRC)
    byt = {t['name']: t for t in m['tensors']}
    fh = open(SRC, 'rb')
    out = []
    def emit(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim == 0: arr = arr.reshape(1)
        fn = name.replace('.', '_') + '.bf16.u16'
        u = bf16(arr)
        p = os.path.join(OUT, fn)
        u.tofile(p)
        out.append(dict(name=name, dtype="BF16", shape=list(arr.shape), shard=0, start=0,
                        end=len(u.tobytes()) - 1, bytes=len(u.tobytes()), file=fn,
                        sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest()))
        print("  %-52s %-18s %d" % (name, str(list(arr.shape)), arr.size))

    def get(n):
        t = byt[n]; nb = t['type'] and (t['type'] == 0 and 4 or t['type'] == 30 and 2 or None)
        if t['type'] == 8:
            nb = int(np.prod(t['dims'])) // 32 * 34
        elif t['type'] in (0, 30):
            nb = int(np.prod(t['dims'])) * (4 if t['type'] == 0 else 2)
        return dequant(t, raw_of(fh, t, m['data_start'], nb))

    print("== norms / small ==")
    emit("mtp.pre_fc_norm_embedding.weight", get("blk.40.nextn.enorm.weight").reshape(-1))
    emit("mtp.pre_fc_norm_hidden.weight",    get("blk.40.nextn.hnorm.weight").reshape(-1))
    hcdn = get("blk.40.nextn.hc_head_down.weight"); emit("mtp.hyper_connection_mixer.input_mix_weight_down.weight", hcdn)
    hcup = get("blk.40.nextn.hc_head_up.weight");   emit("mtp.hyper_connection_mixer.input_mix_weight_up.weight", hcup)
    emit("mtp.hyper_connection_mixer.hc_norm.weight", get("blk.40.nextn.hc_head_norm.weight").reshape(-1))

    eh = get("blk.40.nextn.eh_proj.weight")      # [out=2048, in=4096]
    emit("mtp.fc_embedding.weight", eh[:, :2048])
    emit("mtp.fc_hidden.weight",    eh[:, 2048:])

    print("== per-layer hc ==")
    for pre, gpre in (("attn", "hc_attn"), ("mlp", "hc_ffn")):
        b = "mtp.layers.0.%s_hyper_connection." % pre
        emit(b + "hc_norm.weight", get("blk.40.%s_norm.weight" % gpre).reshape(-1))
        dij = get("blk.40.%s_down_inject.weight" % gpre)   # [out=260, in=8192]
        emit(b + "input_mix_weight_down.weight", dij[:256])
        emit(b + "block_inject_weight.weight",   dij[256:260])
        emit(b + "input_mix_weight_up.weight",   get("blk.40.%s_up.weight" % gpre))

    print("== attention ==")
    emit("mtp.layers.0.self_attn.q_proj.weight", get("blk.40.attn_q.weight"))
    emit("mtp.layers.0.self_attn.k_proj.weight", get("blk.40.attn_k.weight"))
    emit("mtp.layers.0.self_attn.v_proj.weight", get("blk.40.attn_v.weight"))
    emit("mtp.layers.0.self_attn.o_proj.weight", get("blk.40.attn_output.weight"))
    emit("mtp.layers.0.self_attn.q_norm.weight", get("blk.40.attn_q_norm.weight").reshape(-1))
    emit("mtp.layers.0.self_attn.k_norm.weight", get("blk.40.attn_k_norm.weight").reshape(-1))
    iq = get("blk.40.indexer.q_proj.weight"); ik = get("blk.40.indexer.k_proj.weight")
    emit("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", np.concatenate([iq, ik], axis=0))
    emit("mtp.layers.0.self_attn.indexer.q_layernorm.weight", get("blk.40.indexer.q_norm.weight").reshape(-1) - 1.0)
    emit("mtp.layers.0.self_attn.indexer.k_layernorm.weight", get("blk.40.indexer.k_norm.weight").reshape(-1) - 1.0)

    print("== mlp ==")
    emit("mtp.layers.0.mlp.gate.weight", get("blk.40.ffn_gate_inp.weight"))
    emit("mtp.layers.0.mlp.shared_expert_gate.weight", get("blk.40.ffn_gate_inp_shexp.weight").reshape(1, -1))
    emit("mtp.layers.0.mlp.shared_expert.gate_proj.weight", get("blk.40.ffn_gate_shexp.weight"))
    emit("mtp.layers.0.mlp.shared_expert.up_proj.weight",   get("blk.40.ffn_up_shexp.weight"))
    emit("mtp.layers.0.mlp.shared_expert.down_proj.weight", get("blk.40.ffn_down_shexp.weight"))

    print("== experts ==")
    H, FF, NE = 2048, 512, 256
    g_t = byt["blk.40.ffn_gate_exps.weight"]; u_t = byt["blk.40.ffn_up_exps.weight"]; d_t = byt["blk.40.ffn_down_exps.weight"]
    g_raw = raw_of(fh, g_t, m['data_start'], NE*FF*(H//32)*34)
    u_raw = raw_of(fh, u_t, m['data_start'], NE*FF*(H//32)*34)
    d_raw = raw_of(fh, d_t, m['data_start'], NE*H*(FF//32)*34)
    def deq3(raw, ne0, inner, ne2):
        b = np.frombuffer(raw, np.uint8).reshape(ne2, inner, ne0//32, 34)
        sc = b[:, :, :, 0:2].copy().view('<f2').reshape(ne2, inner, ne0//32).astype(np.float32)
        q = b[:, :, :, 2:34].copy().view(np.int8).astype(np.float32)
        return (q * sc[:, :, :, None]).reshape(ne2, inner, ne0)   # [n_expert, out, in]
    G = deq3(g_raw, H, FF, NE)   # [e, ff, hidden]
    U = deq3(u_raw, H, FF, NE)
    D = deq3(d_raw, FF, H, NE)   # [e, hidden, ff]
    gu = np.concatenate([G, U], axis=1)   # [e, 2*ff, hidden]
    guf = os.path.join(OUT, "gate_up_proj.bf16.u16"); bf16(gu).tofile(guf)
    out.append(dict(name="mtp.layers.0.mlp.experts.gate_up_proj", dtype="BF16", shape=[NE, 2*FF, H],
                    shard=0, start=0, end=os.path.getsize(guf)-1, bytes=os.path.getsize(guf), file="gate_up_proj.bf16.u16",
                    sha256=hashlib.sha256(open(guf,'rb').read()).hexdigest()))
    print("  gate_up_proj %s" % (str([NE, 2*FF, H])))
    df = os.path.join(OUT, "down_proj.bf16.u16"); bf16(D).tofile(df)
    out.append(dict(name="mtp.layers.0.mlp.experts.down_proj", dtype="BF16", shape=[NE, H, FF],
                    shard=0, start=0, end=os.path.getsize(df)-1, bytes=os.path.getsize(df), file="down_proj.bf16.u16",
                    sha256=hashlib.sha256(open(df,'rb').read()).hexdigest()))
    print("  down_proj %s" % (str([NE, H, FF])))
    json.dump(out, open(os.path.join(OUT, "mtp-manifest.json"), "w"), indent=1)
    print("manifest: %d tensors -> %s" % (len(out), OUT))

main()