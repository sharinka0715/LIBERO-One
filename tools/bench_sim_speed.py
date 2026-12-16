"""Measure pure simulation speed: build an env and run N zero-action steps, with
no model attached.

Used to tell whether end-to-end slowness is on the simulation or the model side,
and to size the CPU/GPU ratio.
    MUJOCO_GL=egl python -u tools/bench_sim_speed.py --bench libero_orig --steps 200
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulation.environments import libero_bench as LB

p = argparse.ArgumentParser()
p.add_argument("--bench", default="libero_orig")
p.add_argument("--suite", default="libero_spatial")
p.add_argument("--steps", type=int, default=200)
p.add_argument("--resolution", type=int, default=256)
a = p.parse_args()

os.environ["SIM_LIBERO_BENCH_RESOLUTION"] = str(a.resolution)
bp = argparse.ArgumentParser()
LB.LiberoBenchBackend.add_arguments(bp)
bargs = bp.parse_args(["--bench", a.bench, "--suites", a.suite, "--num-trials", "1"])
specs = LB.LiberoBenchBackend.list_episodes(bargs)
print(f"enumerated {len(specs)} episodes, using index 0: {specs[0]}", flush=True)

t0 = time.time()
env = LB.LiberoBenchBackend.create_env(specs[0], seed=0, save_video_dir=None)
t_create = time.time() - t0
t0 = time.time()
obs = env.reset(num_steps_wait=-1)
t_reset = time.time() - t0
img = obs["images"]["agentview"]
print(f"env build {t_create:.2f}s  reset (incl. {env.settle_steps} settling steps) {t_reset:.2f}s  image {img.shape} {img.dtype}",
      flush=True)

act = env.dummy_action()
t0 = time.time()
for i in range(a.steps):
    env.step(act)
    if (i + 1) % 50 == 0:
        dt = time.time() - t0
        print(f"  {i+1} steps  cumulative {dt:.2f}s  {(i+1)/dt:.1f} steps/s", flush=True)
dt = time.time() - t0
print(f"total {a.steps} steps in {dt:.2f}s = {a.steps/dt:.1f} steps/s (one worker, one core)", flush=True)
env.close()
