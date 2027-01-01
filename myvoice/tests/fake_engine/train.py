"""Stand-in for the engine script of the same name; behaviour is chosen by FAKE_ENGINE."""
import os, pathlib, sys, time, zipfile

if os.environ.get("HF_HUB_OFFLINE") != "1":
    sys.exit("voice data must not be processed with hub access enabled")
opt = dict(zip(sys.argv[1::1], sys.argv[2::1]))
mode, out = os.environ.get("FAKE_ENGINE", ""), pathlib.Path(opt["--output-dir"])
print("step=10 loss=1.500000 rf=1.200000 dur=0.300000 dur_mae=4.00 dur_bias=0.10 lr=1.000e-04", flush=True)
def save(name):
    (out / name).mkdir(parents=True)
    (out / name / "adapter_model.safetensors").write_bytes(b"adapter")
    with zipfile.ZipFile(out / name / "trainer_state.pt", "w") as z:
        z.writestr("step", name)


if "--resume" in opt:
    print("RESUMED " + pathlib.Path(opt["--resume"]).name, flush=True)
if mode == "crash":
    save("checkpoint_0000004"); save("checkpoint_0000006"); save("checkpoint_0000008")
    (out / "checkpoint_0000008" / "trainer_state.pt").write_bytes(b"cut off")
    sys.exit("power loss")
if mode == "oom":
    sys.exit("torch.OutOfMemoryError: CUDA out of memory.")
if mode == "hang":
    pathlib.Path(os.environ["FAKE_PID_FILE"]).write_text(str(os.getpid()))
    time.sleep(120)
print("valid step=20 loss=0.900000 rf=0.700000 dur=0.200000 dur_mae=3.00 dur_bias=0.10 (samples=2)", flush=True)
if mode != "empty":
    save("checkpoint_final")
