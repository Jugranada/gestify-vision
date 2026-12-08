import os, sys, json, time, threading, statistics
# Restringir a un núcleo de CPU en Linux para comparar bajo el mismo presupuesto.
if hasattr(os, "sched_getaffinity"):
    cpu=min(os.sched_getaffinity(0)); os.sched_setaffinity(0,{cpu})
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import psutil, torch
from torchvision import models
from torch import nn
from executorch.runtime import Runtime
from pathlib import Path
kind, folder = sys.argv[1:3]
folder=Path(folder)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
config=json.loads((folder/"config.json").read_text())
x=torch.load(folder/"benchmark_input.pt",map_location="cpu",weights_only=True).contiguous()
process=psutil.Process()
def rss():return process.memory_info().rss
baseline=rss(); peak=[baseline]; stop=threading.Event()
def monitor():
    while not stop.is_set():
        peak[0]=max(peak[0],rss()); stop.wait(.002)
thread=threading.Thread(target=monitor,daemon=True);thread.start()
try:
    if kind=="PyTorch":
        model=models.mobilenet_v2(weights=None)
        model.classifier[1]=nn.Linear(model.last_channel,config["num_classes"])
        model.load_state_dict(torch.load(folder/"gestify_mobilenetv2.pth",map_location="cpu",weights_only=True));model.eval()
        run=lambda:model(x)
    else:
        runtime=Runtime.get(); program=runtime.load_program(str(folder/"gestify_mobilenetv2.pte"));method=program.load_method("forward")
        run=lambda:method.execute([x])
    peak[0]=max(peak[0],rss())
    with torch.inference_mode():
        for _ in range(30):run()
        peak[0]=max(peak[0],rss())
        steady=rss()
        times=[]
        for _ in range(100):
            t=time.perf_counter_ns();run();times.append((time.perf_counter_ns()-t)/1e6)
    peak[0]=max(peak[0],rss())
finally:
    stop.set();thread.join()
# Medir latencia sin el hilo de monitorización para evitar su interferencia.
with torch.inference_mode():
    times=[]
    for _ in range(100):
        t=time.perf_counter_ns();run();times.append((time.perf_counter_ns()-t)/1e6)
print(json.dumps({"model":kind,"mean_ms":statistics.mean(times),"median_ms":statistics.median(times),"std_ms":statistics.pstdev(times),"rss_base_MiB":baseline/2**20,"rss_steady_MiB":steady/2**20,"rss_peak_MiB":peak[0]/2**20,"rss_increment_MiB":(peak[0]-baseline)/2**20,"cpu_affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None}))
