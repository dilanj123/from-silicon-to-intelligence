"""Controlled CPU FP32 vs INT8 benchmark: diagnostic MLP + larger microbenchmark."""
import json, os, platform, resource, statistics, time
import numpy as np, onnxruntime as ort
from .generator import features, generate
from .models import group_split

def bench(path, rows, batch_sizes=(1,8,32,128,270), repeats=100):
    start=time.perf_counter(); opts=ort.SessionOptions(); opts.intra_op_num_threads=1; opts.inter_op_num_threads=1
    session=ort.InferenceSession(path,opts,providers=["CPUExecutionProvider"]); cold=(time.perf_counter()-start)*1000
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
    out["peak_rss_mb"]=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1); return out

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
    return {"device":"CPU","machine":platform.machine(),"threads":1,"warmup":10,"repeats":100,
      "boundary":"session.run only; preprocessing excluded, stated explicitly",
      "diagnostic_mlp_40_64_9":{"fp32":bench("models/mlp_fp32.onnx",rows[test]),"int8":bench("models/mlp_int8.onnx",rows[test])},
      "larger_microbenchmark_40_512_512_9_random_weights":{"fp32":bench("models/large_fp32.onnx",rows[test]),"int8":bench("models/large_int8.onnx",rows[test]),
        "note":"microbenchmark only, not a better diagnostic model; random weights"},
      "limits":["CPU only, no GPU claim","tiny diagnostic model overhead-dominated"]}
if __name__=="__main__": print(json.dumps(run(),indent=2))
