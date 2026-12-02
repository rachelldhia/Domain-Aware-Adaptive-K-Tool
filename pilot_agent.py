"""Pilot: jalankan beberapa task VALIDASI lewat agen asli. Tidak menyentuh split test, tidak membekukan config.
Contoh:  python pilot_agent.py --out runs/exp1 --n 6 --writes-only --cfg c4
  --writes-only : hanya task yang butuh write action (uji kemampuan model yang sebenarnya)
  --cfg         : config_id dari shortlist.csv (default: yang tengah). c4 = paling longgar (hampir semua tool)
  --sleep       : jeda detik antar-task (hindari 429)
"""
import argparse, json, os, time
import pandas as pd
from adak import data as D
from adak.encoders import make_encoder
from adak.selector import DomainAwareAdaptiveK, Params
from adak.split import apply_split
from adak.agent import RealAgent

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/exp1"); ap.add_argument("--n", type=int, default=4)
ap.add_argument("--writes-only", action="store_true"); ap.add_argument("--cfg", default=None)
ap.add_argument("--sleep", type=float, default=0.0)
a = ap.parse_args()
cfg = json.load(open("config.json"))
if a.sleep: cfg["agent"]["sleep_between_tasks"] = a.sleep
tools = D.load_workbench_tools(cfg["workbench_repo"], cfg["tool_text"]["split_name"])
tasks = D.load_workbench_tasks(cfg["workbench_repo"])
val, _ = apply_split(tasks, json.load(open(os.path.join(a.out, "split.json"))))
sel = DomainAwareAdaptiveK(tools, make_encoder(cfg["encoder"]))

sl_path = os.path.join(a.out, "shortlist.csv")
if os.path.exists(sl_path):
    sl = pd.read_csv(sl_path)
    c = sl[sl.config_id == a.cfg].iloc[0] if a.cfg else sl.iloc[len(sl) // 2]
    params = Params(float(c.epsilon), float(c.tau), int(c.min_k), int(c.max_k)); cid = c.config_id
else:
    params, cid = Params(0.3, 0.1, 2, 16), "default"
print("config:", cid, params, "| model:", cfg["agent"]["model"], "| structured:", cfg["agent"].get("structured_outputs"))

# satu task per template, bergantian single-domain / multi-domain
pool = [t for t in val if t.write_tools] if a.writes_only else val
first = {}
for t in pool: first.setdefault(t.base_template, t)
single = [t for t in first.values() if t.n_domains == 1]; multi = [t for t in first.values() if t.n_domains > 1]
pick, i, j = [], 0, 0
while len(pick) < a.n and (i < len(single) or j < len(multi)):
    if i < len(single): pick.append(single[i]); i += 1
    if len(pick) < a.n and j < len(multi): pick.append(multi[j]); j += 1

agent = RealAgent(cfg["agent"], {t.id: t for t in tools}, cfg["workbench_repo"])
stats = dict(n=0, ok=0, infra=0, empty=0, retried=0, tok=0, lat=0.0)
for t in pick:
    A, S = sel.score([t.query]); s = sel.select(A[0], S[0], params)
    r = agent.run(t, s.tool_ids)
    stats["n"] += 1; stats["ok"] += bool(r.success and not r.infra_error); stats["lat"] += r.latency
    stats["infra"] += bool(r.infra_error); stats["empty"] += bool(r.infra_error and "empty_llm" in r.infra_error)
    stats["retried"] += r.attempts > 1; stats["tok"] += r.total_tokens or 0
    print("-" * 70)
    print("TASK      :", t.query[:160])
    print("domains   : true", t.domains, "| predicted", s.domains, "| tools", len(s.tool_ids))
    print("write tool: needed", t.write_tools, "| all selected:", set(t.write_tools) <= set(s.tool_ids))
    print("success   :", r.success, "| side_effects:", r.side_effects)
    print("errors    : infra =", (r.infra_error or "None")[:110], "| agent =", r.agent_error)
    print("tokens    : in", r.input_tokens, "out", r.output_tokens, "| calls", r.llm_calls, "| latency %.1fs" % r.latency)
    print("diag      : attempts", r.attempts, "| finish", r.finish_reasons[:4])
    print("calls     :", [c[:90] for c in r.predicted_calls])
    print("response  :", (r.final_response or "")[:160].replace("\n", " "))
print("=" * 70)
n = max(stats["n"], 1)
print(f"RINGKASAN: {stats['n']} task | sukses {stats['ok']} | infra_error {stats['infra']} (respons kosong {stats['empty']}) | "
      f"perlu retry {stats['retried']} | rata2 token {stats['tok']//n} | rata2 latensi {stats['lat']/n:.1f}s")
