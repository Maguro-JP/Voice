"""Stand-in for the engine script of the same name; behaviour is chosen by FAKE_ENGINE."""
import os, pathlib, sys, time

if os.environ.get("HF_HUB_OFFLINE") != "1":
    sys.exit("voice data must not be processed with hub access enabled")
opt = dict(zip(sys.argv[1::1], sys.argv[2::1]))
mode, out = os.environ.get("FAKE_ENGINE", ""), pathlib.Path(opt["--output-dir"])
print("step=10 loss=1.500000 rf=1.200000 dur=0.300000 dur_mae=4.00 dur_bias=0.10 lr=1.000e-04", flush=True)
if mode == "oom":
    sys.exit("torch.OutOfMemoryError: CUDA out of memory.")
if mode == "hang":
    pathlib.Path(os.environ["FAKE_PID_FILE"]).write_text(str(os.getpid()))
    time.sleep(120)
print("valid step=20 loss=0.900000 rf=0.700000 dur=0.200000 dur_mae=3.00 dur_bias=0.10 (samples=2)", flush=True)
for name in ("checkpoint_final", "checkpoint_best_val_loss_0000020_0.900000",
             "checkpoint_best_val_loss_0000010_1.100000"):
    if mode != "empty":
        (out / name).mkdir(parents=True)
        (out / name / "adapter_model.safetensors").write_bytes(b"adapter")
