"""Controlled CPU FP32 vs INT8 benchmark: diagnostic MLP + larger microbenchmark."""
import json, os, platform, resource, statistics, subprocess, sys, time
import numpy as np, onnxruntime as ort
from .generator import features, generate
from .models import group_split

def current_rss_mb():
    """Current resident memory. (ru_maxrss is a high-water mark and
    can inherit the parent process peak, so it is not used here.)"""
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1])/1024,1)
    except OSError:
        pass
    # Fallback only (no /proc): ru_maxrss is KiB on Linux, bytes on
    # macOS, and is a high-water mark either way -- sampled, not peak.
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(raw/1024/1024,1) if platform.system()=="Darwin" else round(raw/1024,1)

def _bench_in_process(path, rows, batch_sizes=(1,8,32,128,270), repeats=100):
    start=time.perf_counter(); opts=ort.SessionOptions(); opts.intra_op_num_threads=1; opts.inter_op_num_threads=1
    session=ort.InferenceSession(path,opts,providers=["CPUExecutionProvider"]); cold=(time.perf_counter()-start)*1000
    peak_rss=current_rss_mb()
    out={"cold_session_ms":round(cold,3),"size_bytes":os.path.getsize(path),"batches":{}}
    for batch in batch_sizes:
        data=np.tile(rows,(int(np.ceil(batch/len(rows))),1))[:batch].astype(np.float32)
        for _ in range(10): session.run(None,{"features":data})
        times=[]
        for _ in range(repeats):
            t=time.perf_counter(); session.run(None,{"features":data}); times.append((time.perf_counter()-t)*1000)
        times.sort(); median=statistics.median(times)
        out["batches"][str(batch)]={"p50_ms":round(median,4),"p95_ms":round(times[int(.95*len(times))-1],4),
          "p99_ms":round(times[int(.99*len(times))-1],4),"throughput_per_s":round(batch/(median/1000),1)}
    # Sampled RSS (after session creation and after benchmarking),
    # not a guaranteed true peak during inference.
    out["sampled_rss_mb"]=max(peak_rss,current_rss_mb()); return out

def bench(path, rows, batch_sizes=(1,8,32,128,270), repeats=100):
    """Benchmark one model in a fresh subprocess.

    Peak RSS is a process high-water mark, so measuring FP32 then
    INT8 in one process attributes the first model's peak to the
    second. Each backend therefore runs isolated; the worker
    regenerates the same pinned rows and reports its own baseline
    (before session creation) and peak RSS.
    """
    cmd=[sys.executable,"-m","src.benchmark_inference","--worker",path,
         ",".join(str(b) for b in batch_sizes),str(repeats)]
    # Rows go over stdin so the worker does not regenerate data
    # (which would set its RSS peak before the session exists).
    done=subprocess.run(cmd,input=json.dumps(np.asarray(rows).tolist()),
                        capture_output=True,text=True,check=True)
    return json.loads(done.stdout.strip().splitlines()[-1])

def _worker(path, batch_sizes, repeats):
    rows=np.array(json.loads(sys.stdin.read()),dtype=np.float32)
    baseline=current_rss_mb()
    out=_bench_in_process(path,rows,batch_sizes,repeats)
    out["baseline_rss_mb"]=baseline
    out["sampled_rss_delta_mb"]=round(out["sampled_rss_mb"]-baseline,1)
    out["memory_method"]="isolated subprocess per backend; sampled RSS (post-session and post-benchmark) minus pre-session baseline; not proven peak"
    print(json.dumps(out))

def make_large():
    import torch
    from .pytorch_mlp import export_onnx, quantise_int8
    torch.manual_seed(0)
    model=torch.nn.Sequential(torch.nn.Linear(40,512),torch.nn.ReLU(),torch.nn.Linear(512,512),torch.nn.ReLU(),torch.nn.Linear(512,9))
    # wrap to accept raw features with identity scaler buffers via export of plain model: input name differs, so use wrapper
    class Wrap(torch.nn.Module):
        def __init__(self,m): super().__init__(); self.m=m
        def forward(self,x): return self.m(x)
    os.makedirs("models",exist_ok=True)
    torch.onnx.export(Wrap(model),torch.zeros(1,40), "models/large_fp32.onnx",input_names=["features"],output_names=["scores"],dynamic_axes={"features":{0:"batch"},"scores":{0:"batch"}},opset_version=17,dynamo=False)
    quantise_int8("models/large_fp32.onnx","models/large_int8.onnx")

def run():
    traces,labels,groups=generate(); rows=features(traces).astype(np.float32); _,test=group_split(labels,groups)
    if not os.path.exists("models/mlp_fp32.onnx"):
        from .evaluate_phase2 import run as phase2; phase2()
    make_large()
    return {"device":"CPU","machine":platform.machine(),"platform":platform.platform(),
      "python":platform.python_version(),"onnxruntime":ort.__version__,
      "numpy":np.__version__,"threads":1,"warmup":10,"repeats":100,
      "boundary":"session.run only; preprocessing excluded, stated explicitly",
      "diagnostic_mlp_40_64_9":{"fp32":bench("models/mlp_fp32.onnx",rows[test]),"int8":bench("models/mlp_int8.onnx",rows[test])},
      "larger_microbenchmark_40_512_512_9_random_weights":{"fp32":bench("models/large_fp32.onnx",rows[test]),"int8":bench("models/large_int8.onnx",rows[test]),
        "note":"microbenchmark only, not a better diagnostic model; random weights"},
      "limits":["CPU only, no GPU claim","tiny diagnostic model overhead-dominated"]}
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--worker":
        _worker(sys.argv[2],tuple(int(b) for b in sys.argv[3].split(",")),int(sys.argv[4]))
    else:
        print(json.dumps(run(),indent=2))
