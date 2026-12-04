import os, subprocess, threading, time, statistics, re
ENG="/home/yu/src/Strata-0.2.18/engine/build-q4lite/strata"
PACK="/home/yu/models/qwen4-35b-a3b/pack"
NAT="/home/yu/models/qwen4-35b-a3b/split/Qwen4-35B-A3B-Heretic-IQ4_XS-split.gguf"
RT="/home/yu/work/qwen4/mtp/rt"
def load(n): return [int(x) for x in open("/home/yu/work/qwen4/prompt-%s.txt"%n).read().split(",")]
P={n:load(n) for n in ("code","8192","32768")}
def run(tag, extra):
    cmd=[ENG,"--serve","--pack",PACK,"--native",NAT,"--gpu","1,2,0","--layer-split","18,32",
         "--mtp",RT,"--max-context","1048576","--prefill","4096","--prefill-pipe","1",
         "--kv","q4_0","--kv-resident","1048576","--expert-cache","auto",
         "--expert-profile",PACK+"/expert-profile.bin"]+extra
    logf="/tmp/r2_%s.log"%tag
    lf=open(logf,"wb")
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=lf,
                       env=dict(os.environ,STRATA_PREFILL_ROUTED_STREAM="1",STRATA_PREFILL_EQUAL="1"),
                       bufsize=1,text=True)
    lines=[]; threading.Thread(target=lambda:[lines.append(l.rstrip()) for l in p.stdout],daemon=True).start()
    def wait(pred,to):
        t0=time.time()
        while time.time()-t0<to:
            for l in list(lines):
                if pred(l): return l
            if p.poll() is not None: return None
            time.sleep(0.05)
        return None
    ok=wait(lambda l:l.startswith("READY"),900) is not None
    r={}
    if ok:
        for lab,prompt,mn in [("w0","code",8)]+[("d%d"%i,"code",96) for i in (1,2,3)]+[("p8","8192",8),("p32a","32768",8),("p32b","32768",8)]:
            lines.clear()
            try: p.stdin.write("GEN %d %s\n"%(mn,",".join(map(str,P[prompt])))); p.stdin.flush()
            except Exception: ok=False; break
            d=wait(lambda l:l.startswith("DONE"),1800)
            if d is None: ok=False; break
            f=d.split(); r[lab]=(int(f[2])/float(f[3])*1000, mn/float(f[4])*1000)
    try: p.stdin.write("QUIT\n"); p.stdin.flush()
    except Exception: pass
    time.sleep(1); p.kill(); lf.close()
    ds=[v[1] for k,v in r.items() if k.startswith("d")]; p32=[r[k][0] for k in ("p32a","p32b") if k in r]
    acc=re.findall(r"drafts accepted (\d+) of (\d+)", open(logf,errors="ignore").read())
    print("  %-26s %s | 8K %7.1f | 32K热 %7.1f | 解码 max%6.2f/中位%6.2f | draft %s" % (
        tag, "OK" if ok else "FAIL", r.get("p8",(0,0))[0], max(p32) if p32 else 0,
        max(ds) if ds else 0, statistics.median(ds) if ds else 0, acc[-1] if acc else "?"), flush=True)
print("=== 1M 下 spec/min-p/pipeline/prefill 重扫 ===", flush=True)
run("ctrl_spec2_p090_pw4", ["--spec","2","--spec-min-p","0.90","--pipeline-windows","4"])
run("spec2_p085", ["--spec","2","--spec-min-p","0.85","--pipeline-windows","4"])
run("spec2_p095", ["--spec","2","--spec-min-p","0.95","--pipeline-windows","4"])
run("spec3_p090", ["--spec","3","--spec-min-p","0.90","--pipeline-windows","4"])
run("pw8", ["--spec","2","--spec-min-p","0.90","--pipeline-windows","8"])
run("prefill2048", ["--spec","2","--spec-min-p","0.90","--pipeline-windows","4","--prefill","2048"])
run("prefill8192", ["--spec","2","--spec-min-p","0.90","--pipeline-windows","4","--prefill","8192"])
