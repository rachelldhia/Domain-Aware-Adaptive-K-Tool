"""Pemeriksa kesehatan hasil run.  Pakai:  python check_run.py [--out runs/exp1]
Mencetak OK / PERHATIAN / GAGAL untuk tiap tahap. Aman dijalankan kapan saja (hanya membaca file)."""
import argparse, json, os
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs/exp1"); a = ap.parse_args()
P = lambda f: os.path.join(a.out, f)
bad = warn = 0
missing_stages = []
def ok(m): print("  OK         ", m)
def wr(m):
    global warn; warn += 1; print("  PERHATIAN  ", m)
def fl(m):
    global bad; bad += 1; print("  GAGAL      ", m)

def runs_health(df, name):
    n = len(df); inf = df["infra_error"].notna().sum() if "infra_error" in df else 0
    empty = df["infra_error"].astype(str).str.contains("empty_llm", na=False).sum() if "infra_error" in df else 0
    rate = inf / max(n, 1)
    (ok if rate <= 0.02 else wr if rate <= 0.10 else fl)(f"{name}: error API/infra {inf}/{n} ({rate:.1%}), respons kosong {empty}")
    none_tok = df["total_tokens"].isna().sum()
    (ok if none_tok == 0 else wr)(f"{name}: token tidak terbaca (None) pada {none_tok}/{n} task")
    done = df[df["infra_error"].isna()]
    if len(done):
        w = done[done["write_tools"].apply(lambda x: len(x) > 0)]
        if len(w):
            sr = w["success"].mean()
            (ok if sr >= 0.4 else wr)(f"{name}: success pada task yang butuh write action = {sr:.1%} (n={len(w)})" + ("" if sr >= 0.4 else "  -> model mungkin terlalu lemah"))
        print(f"               info: rata-rata token/task {done['total_tokens'].mean():.0f} | rata-rata latensi {done['latency'].mean():.1f}s | rata-rata |S(q)| {done['n_tools'].mean():.1f}")

print(f"\n== 1. prepare  ({P('split.json')})")
if not os.path.exists(P("split.json")):
    print("  (belum dijalankan)"); sp = None
    missing_stages.append("prepare")
else:
    sp = json.load(open(P("split.json")))
    v, t = set(sp["validation_templates"]), set(sp["test_templates"])
    (ok if not (v & t) else fl)(f"validasi {sp['n_val_tasks']} task / {len(v)} template; test {sp['n_test_tasks']} / {len(t)}; irisan template = {len(v & t)}")
    (ok if sp.get("n_tools") == 27 else wr)(f"jumlah tool = {sp.get('n_tools')} (harapan 27)")
    (ok if "UNPINNED" not in str(sp.get("encoder")) else wr)(f"encoder = {sp.get('encoder')}  (revisi belum di-pin)" if "UNPINNED" in str(sp.get("encoder")) else f"encoder = {sp.get('encoder')}")
    if sp.get("mock"): wr("run ini MOCK (data sintetis) - bukan hasil penelitian")

print(f"\n== 2. tune")
if not os.path.exists(P("shortlist.csv")):
    print("  (belum dijalankan)")
    missing_stages.append("tune")
else:
    sl = pd.read_csv(P("shortlist.csv")); g = pd.read_csv(P("grid_offline_validation.csv"))
    ok(f"{len(g)} konfigurasi dievaluasi; shortlist {len(sl)} baris; rasio token {sl.token_ratio.min():.2f}-{sl.token_ratio.max():.2f}; write_cov {sl.write_cov.min():.2f}-{sl.write_cov.max():.2f}")
    (ok if len(sl) >= 3 else wr)(f"shortlist berisi {len(sl)} konfigurasi (disarankan >= 3 agar ada pembanding)")

print(f"\n== 3. validate")
if not os.path.exists(P("validation_ckpt.jsonl")):
    print("  (belum dijalankan)")
    missing_stages.append("validate")
else:
    vr = pd.read_json(P("validation_ckpt.jsonl"), lines=True)
    last = vr.drop_duplicates(["config_id", "task_idx"], keep="last")
    if sp:
        per = last.groupby("config_id").size()
        (ok if (per == sp["n_val_tasks"]).all() else wr)(f"task per konfigurasi: { {k: int(v) for k, v in per.items()} } (harapan {sp['n_val_tasks']} tiap konfigurasi)")
    runs_health(last, "validasi")
    (ok if os.path.exists(P("frozen_config.json")) else wr)("frozen_config.json " + ("ada" if os.path.exists(P("frozen_config.json")) else "belum ada (validate belum selesai)"))
    if not os.path.exists(P("frozen_config.json")):
        missing_stages.append("validate/freeze")
    if os.path.exists(P("validation_ranking.csv")): print(pd.read_csv(P("validation_ranking.csv")).round(3).to_string(index=False))

print(f"\n== 4. test")
if not os.path.exists(P("test_logs.jsonl")):
    missing_stages.append("test")
    print("  (belum dijalankan)" + ("  [ada checkpoint parsial]" if os.path.exists(P("test_ckpt.jsonl")) else ""))
else:
    tl = pd.read_json(P("test_logs.jsonl"), lines=True)
    (ok if tl.task_idx.is_unique else fl)(f"{len(tl)} baris, task unik = {tl.task_idx.is_unique}")
    if sp:
        (ok if set(tl.base_template) <= set(sp["test_templates"]) else fl)("semua task test berasal dari template test (tidak ada kebocoran dari validasi)")
        (ok if len(tl) == sp["n_test_tasks"] else wr)(f"jumlah baris {len(tl)} vs harapan {sp['n_test_tasks']}")
    if os.path.exists(P("frozen_config.json")):
        fz = json.load(open(P("frozen_config.json")))
        (ok if set(tl.config_id) == {fz["config_id"]} else fl)(f"test memakai satu konfigurasi beku: {set(tl.config_id)}")
    runs_health(tl, "test")

print(f"\n== 5. report")
print("  " + ("ada: " + P("report.md") if os.path.exists(P("report.md")) else "(belum dijalankan)"))
if not os.path.exists(P("report.md")):
    missing_stages.append("report")
status = ("GAGAL" if bad else "BELUM LENGKAP" if missing_stages
          else "SIMULASI - BUKAN HASIL RISET" if (sp and sp.get("mock"))
          else "PERLU REVIEW" if warn else "LENGKAP - PERLU VERIFIKASI ILMIAH")
print(f"\nRINGKASAN: {bad} GAGAL, {warn} PERHATIAN | STATUS: {status}")
if missing_stages:
    print("Tahap yang belum selesai:", ", ".join(missing_stages))
print("Pemeriksaan otomatis tidak membuktikan validitas hasil LLM atau metodologi penelitian.")
