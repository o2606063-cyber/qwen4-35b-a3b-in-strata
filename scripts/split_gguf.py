#!/usr/bin/env python3
"""Split Qwen4-35B-A3B's fused GGUF tensors into the separate form Strata's qwen4exp layout names.

The converter merges four pairs with torch.cat(..., dim=0)  (llama.cpp conversion/qwen.py::_merge_shared_input):
    attn_qkv_gate       = cat(attn_qkv, attn_gate)           linear-attention layers only
    hc_attn_down_inject = cat(hc_attn_down, hc_attn_inject)  every layer
    hc_ffn_down_inject  = cat(hc_ffn_down, hc_ffn_inject)    every layer
    ssm_beta_alpha      = cat(ssm_beta, ssm_alpha)           linear-attention layers only

torch dim 0 of [out, in] is GGUF ne1, and every quant type blocks along ne0 (the contiguous / in dim), so
splitting ne1 into whole rows is a plain byte copy: no dequantize, no requantize, nothing to lose.
Row size comes from gguf-py's own n_bytes, not a table kept here.
"""
import collections, json, os, struct, sys, hashlib

sys.path.insert(0, '/home/yu/src/llama.cpp/gguf-py')
from gguf import GGUFReader, GGML_QUANT_SIZES

MAGIC = 0x46554747
SCALAR = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

def parse_header(path):
    f = open(path, 'rb')
    if struct.unpack('<I', f.read(4))[0] != MAGIC: raise SystemExit("not a GGUF")
    version = struct.unpack('<I', f.read(4))[0]
    assert version == 3, version
    n_tensors = struct.unpack('<Q', f.read(8))[0]
    n_kv = struct.unpack('<Q', f.read(8))[0]
    kv_start = 24
    alignment = 32
    kv = {}
    def rdstr():
        n = struct.unpack('<Q', f.read(8))[0]
        return f.read(n)
    for _ in range(n_kv):
        key = rdstr().decode()
        vt = struct.unpack('<I', f.read(4))[0]
        if vt == 8:
            val = rdstr()
            if key == 'general.alignment': alignment = struct.unpack('<I', val)[0]
        elif vt == 9:
            at = struct.unpack('<I', f.read(4))[0]
            ac = struct.unpack('<Q', f.read(8))[0]
            if at == 8:
                for _ in range(ac): f.seek(struct.unpack('<Q', f.read(8))[0], 1)
            else:
                f.seek(SCALAR[at] * ac, 1)
        else:
            sz = SCALAR[vt]
            raw = f.read(sz)
            if sz in (4, 8) and key.startswith('qwen4exp.'):
                kv[key] = struct.unpack('<I' if sz == 4 else '<Q', raw)[0]
    kv_end = f.tell()
    tens = []
    for _ in range(n_tensors):
        name = rdstr().decode()
        nd = struct.unpack('<I', f.read(4))[0]
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        tt = struct.unpack('<I', f.read(4))[0]
        off = struct.unpack('<Q', f.read(8))[0]
        tens.append(dict(name=name, dims=dims, type=tt, off=off))
    ti_end = f.tell()
    data_start = (ti_end + alignment - 1) // alignment * alignment
    f.close()
    return dict(version=version, n_tensors=n_tensors, n_kv=n_kv, kv_start=kv_start, kv_end=kv_end,
                alignment=alignment, tensors=tens, data_start=data_start, kv=kv)

def plan(kv):
    N = kv['qwen4exp.embedding_length']; NH = kv['qwen4exp.attention.head_count']
    NHK = kv['qwen4exp.attention.head_count_kv']; VH = kv['qwen4exp.ssm.time_step_rank']
    S = kv['qwen4exp.ssm.state_size']; KH = kv['qwen4exp.ssm.group_count']
    HC = kv['qwen4exp.hyper_connection.count']; LR = kv['qwen4exp.hyper_connection.low_rank']
    conv, vdim = 2*S*KH + S*VH, S*VH
    geom = dict(n_embd=N, n_layers=kv['qwen4exp.block_count'], n_head=NH, n_head_kv=NHK, gd=NH//NHK,
                ssm_v_heads=VH, ssm_conv_channels=conv, ssm_value_dim=vdim, hc=HC, hc_lr=LR,
                n_expert=kv['qwen4exp.expert_count'], n_expert_used=kv['qwen4exp.expert_used_count'],
                n_ff=kv['qwen4exp.expert_feed_forward_length'])
    return geom, {
        'attn_qkv_gate':       [('attn_qkv', conv), ('attn_gate', vdim)],
        'hc_attn_down_inject': [('hc_attn_down', LR), ('hc_attn_inject', HC)],
        'hc_ffn_down_inject':  [('hc_ffn_down', LR), ('hc_ffn_inject', HC)],
        'ssm_beta_alpha':      [('ssm_beta', VH), ('ssm_alpha', VH)],
    }

def leaf(name):
    b = name[:-7] if name.endswith('.weight') else name
    return b.split('.', 2)[-1] if b.count('.') >= 2 else b

def main():
    srcp = "/home/yu/models/qwen4-35b-a3b/Qwen4-35B-A3B-Heretic-IQ4_XS.gguf"
    outd = "/home/yu/models/qwen4-35b-a3b/split"
    outp = os.path.join(outd, "Qwen4-35B-A3B-Heretic-IQ4_XS-split.gguf")
    os.makedirs(outd, exist_ok=True)
    src = parse_header(srcp)
    r = GGUFReader(srcp)
    if [t.name for t in r.tensors] != [t['name'] for t in src['tensors']]:
        raise SystemExit("my parser and gguf-py disagree on tensor order")
    for i, t in enumerate(src['tensors']):
        gt = r.tensors[i]
        if list(gt.shape) != t['dims'] or int(gt.tensor_type) != t['type']:
            raise SystemExit("dims/type disagree at %s" % t['name'])
        t['nbytes'] = int(gt.n_bytes)
        bs, ts = GGML_QUANT_SIZES[gt.tensor_type]
        t['blocksize'] = bs
        # cross-check n_bytes against the format table too
        calc = (t['dims'][0] // bs) * ts
        for d in t['dims'][1:]: calc *= d
        if calc != t['nbytes']:
            raise SystemExit("n_bytes disagreement at %s: %d vs %d" % (t['name'], t['nbytes'], calc))
    geom, SPLITS = plan(src['kv'])
    al = src['alignment']
    print("geometry from file:", json.dumps(geom))
    print("alignment", al, "| src n_tensors", src['n_tensors'], "| data_start", src['data_start'])

    order = sorted(src['tensors'], key=lambda t: t['off'])
    outp_t = []
    for t in order:
        lf = leaf(t['name'])
        if lf in SPLITS and len(t['dims']) == 2:
            ne0, ne1 = t['dims']
            if ne0 % t['blocksize']:
                raise SystemExit("%s: ne0 %d is not whole blocks of %d" % (t['name'], ne0, t['blocksize']))
            if t['nbytes'] % ne1:
                raise SystemExit("%s: n_bytes %d is not %d whole rows" % (t['name'], t['nbytes'], ne1))
            rowb = t['nbytes'] // ne1
            total = sum(rr for _, rr in SPLITS[lf])
            if total != ne1:
                raise SystemExit("%s: ne1 %d != planned %d" % (t['name'], ne1, total))
            off_in_t = 0
            for partname, rows in SPLITS[lf]:
                newname = t['name'].replace('.' + lf + '.', '.' + partname + '.')
                outp_t.append(dict(name=newname, dims=[ne0, rows], type=t['type'], src=t,
                                   src_byte=off_in_t, nbytes=rows * rowb, rowb=rowb))
                off_in_t += rows * rowb
            if off_in_t != t['nbytes']:
                raise SystemExit("split does not cover %s" % t['name'])
        else:
            q = dict(t); q['src'] = t; q['src_byte'] = 0
            outp_t.append(q)

    def strsz(s): return 8 + len(s.encode())
    ti_bytes = sum(strsz(t['name']) + 4 + 8*len(t['dims']) + 4 + 8 for t in outp_t)
    out_ti_end = src['kv_start'] + (src['kv_end'] - src['kv_start']) + ti_bytes
    out_ds = (out_ti_end + al - 1) // al * al
    off = 0
    for t in outp_t:
        if off % al: off += al - (off % al)
        t['off'] = off; off += t['nbytes']
    total_data = off
    print("out n_tensors", len(outp_t), "| data bytes", total_data, "| predicted file size", out_ds + total_data)
    st = os.statvfs(outd)
    if st.f_bavail * st.f_frsize < out_ds + total_data + (1 << 30):
        raise SystemExit("not enough free space")
    if os.path.exists(outp): os.remove(outp)

    big = 32 << 20
    with open(srcp, 'rb') as fi, open(outp, 'wb') as fo:
        fo.write(struct.pack('<I', MAGIC) + struct.pack('<I', src['version']) +
                 struct.pack('<Q', len(outp_t)) + struct.pack('<Q', src['n_kv']))
        fi.seek(src['kv_start'])
        left = src['kv_end'] - src['kv_start']
        while left:
            b = fi.read(min(big, left)); fo.write(b); left -= len(b)
        for t in outp_t:
            nb = t['name'].encode()
            fo.write(struct.pack('<Q', len(nb))); fo.write(nb)
            fo.write(struct.pack('<I', len(t['dims'])))
            for d in t['dims']: fo.write(struct.pack('<Q', d))
            fo.write(struct.pack('<I', t['type']))
            fo.write(struct.pack('<Q', t['off']))
        pad = out_ds - fo.tell()
        if not (0 <= pad < al): raise SystemExit("bad pad %d" % pad)
        fo.write(b'\x00' * pad)
        for i, t in enumerate(outp_t):
            fi.seek(src['data_start'] + t['src']['off'] + t['src_byte']); fo.seek(out_ds + t['off'])
            left = t['nbytes']
            while left:
                b = fi.read(min(big, left))
                if not b: raise SystemExit("short read on " + t['name'])
                fo.write(b); left -= len(b)
            if (i + 1) % 300 == 0: print("  copied %d/%d" % (i + 1, len(outp_t)), flush=True)
    print("written", outp, os.path.getsize(outp), flush=True)

    print("verifying: every output tensor's bytes against its source rows ...", flush=True)
    def h(f, pos, n):
        d = hashlib.sha256(); f.seek(pos); left = n
        while left:
            b = f.read(min(big, left)); d.update(b); left -= len(b)
        return d.hexdigest()
    by_src = collections.defaultdict(list)
    for t in outp_t: by_src[id(t['src'])].append(t)
    bad = checked = 0; examples = []
    with open(srcp, 'rb') as fi, open(outp, 'rb') as fo:
        for t in order:
            sh = h(fi, src['data_start'] + t['off'], t['nbytes'])
            outs = sorted(by_src[id(t)], key=lambda q: q['src_byte'])
            cat = hashlib.sha256()
            for q in outs:
                fo.seek(out_ds + q['off']); left = q['nbytes']
                while left:
                    b = fo.read(min(big, left)); cat.update(b); left -= len(b)
            checked += 1
            if cat.hexdigest() != sh:
                bad += 1; print("  MISMATCH", t['name'], flush=True)
            if len(outs) > 1 and len(examples) < 4:
                examples.append(dict(src=t['name'], src_shape=t['dims'], src_bytes=t['nbytes'], src_sha256=sh,
                                     parts=[dict(name=q['name'], shape=q['dims'], bytes=q['nbytes'],
                                                 rowbytes=q['rowb']) for q in outs]))
    print("checked %d source tensors, %d mismatches" % (checked, bad))
    rep = dict(geometry=geom, src_tensors=src['n_tensors'], out_tensors=len(outp_t),
               out_file=outp, out_bytes=os.path.getsize(outp), mismatches=bad, examples=examples)
    print(json.dumps(rep, indent=2))
    json.dump(rep, open('/home/yu/work/qwen4/split_report.json', 'w'), indent=2)
    if bad: raise SystemExit(1)
    print("OK: byte-for-byte lossless")

main()