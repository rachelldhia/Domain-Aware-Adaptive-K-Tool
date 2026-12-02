# Domain-Aware Adaptive-k: panduan versi untuk audit penelitian

**Basis kode:** GitHub `rachelldhia/Domain-Aware-Adaptive-K-Tool`, commit `bb082e287459b3410ac41e3071b95a149f9e3cb3` (1 Desember 2026), dengan perbaikan pada ZIP revisi sebelumnya dan penguatan lanjutan.

**Status:** kode siap diuji secara bertahap, **bukan** bukti bahwa eksperimen asli sudah berhasil, bukan pula jaminan kelulusan/approval. Lingkungan pengujian ini tidak memiliki WorkBench lengkap, model embedding terunduh, atau API key yang mengizinkan uji LLM sungguhan.

## Apa yang diperbaiki

1. **Selector**: `min_k` selalu dipenuhi selama seluruh katalog mencukupi; bila domain yang diprediksi kekurangan tools, perluas domain mengikuti skor domain. Pengecekan parameter non-finite, bentuk skor, dan batas jumlah dilakukan eksplisit bahkan dengan `python -O`.
2. **Metrik**: `latency` adalah gabungan retrieval + seluruh pekerjaan agent, termasuk penyusunan prompt. Pemilihan parameter final tidak lagi menjumlah retrieval dua kali. Token riil hanya menggunakan `usage` dari API. Perhitungan definisi tool `cl100k_base` adalah *proxy*, bukan tagihan token Gemini yang sebenarnya.
3. **Evaluasi error**: kegagalan agent/tool dihitung sebagai task gagal; error jaringan/kuota dicatat sebagai infra error. Tidak ada pembekuan parameter, penyimpanan final test, atau penulisan report bila task belum lengkap, error infra masih tersisa, atau token pemanggilan API hilang.
4. **Reproducibility**: perubahan versi WorkBench, definisi tool, versi package, konfigurasi, implementasi Python dan model setelah `prepare` akan ditolak. Run baru harus dibuat bila terjadi perubahan. Snapshot implementasi tersimpan di `manifest.json`.
5. **Data leakage**: `ablation_offline.py` sekarang membaca **validation set saja**. Data test hanya boleh dipakai sekali setelah parameter final dikunci.
6. **Pengujian**: `test_logic.py` menguji invariant selector dan kasus error/NaN/missing usage. `preflight_real.py` memeriksa kelengkapan WorkBench dan integrasi yang terpasang **tanpa memanggil LLM**.
7. **Laporan**: mencantumkan informasi model/encoder/versi WorkBench, serta batasan klaim single-method.

**Penting secara metodologis:** fallback domain untuk memenuhi `min_k` adalah perubahan perilaku algoritma. Tuliskan langkah ini pada pseudocode, flowchart, dan bab metode. Jika dosen ingin aturan domain *tidak pernah* diperluas, desain alternatif harus dibahas secara eksplisit, bukan diam-diam mengabaikan `min_k`.

## Persiapan VS Code / Windows (PowerShell)

Jalankan dari root project. Gunakan **Python 3.12** agar selaras dengan WorkBench.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
git clone https://github.com/olly-styles/WorkBench.git WorkBench
git -C WorkBench checkout 49c7dfd
.\.venv\Scripts\python.exe -m pip install -e .\WorkBench
.\.venv\Scripts\python.exe test_logic.py
.\.venv\Scripts\python.exe preflight_real.py
```

Jika folder `WorkBench` sudah ada, pastikan isinya benar dan lakukan `git -C WorkBench status` serta `git -C WorkBench rev-parse HEAD` sebelum mencoba clone ke nama yang sama. Jangan menghapus data penelitian tanpa cadangan. Untuk penggunaan LLM asli, simpan API key yang sesuai di `.env` lokal dan **jangan unggah ke GitHub**. File `.env` di root project atau `WorkBench/.env` dapat dibaca oleh adaptor real.

## Simulasi aman tanpa API

```powershell
python run_experiment.py prepare  --out runs/smoke_new --mock
python run_experiment.py tune     --out runs/smoke_new --mock
python run_experiment.py validate --out runs/smoke_new --mock
python run_experiment.py test     --out runs/smoke_new --mock
python run_experiment.py report   --out runs/smoke_new --mock
python check_run.py --out runs/smoke_new
```

Hasil `--mock` memakai data dan agent sintetis. **Dilarang memasukkan angka mock sebagai hasil penelitian.**

## Eksperimen asli

**Sebelum menjalankan:** setujui di kelompok dan dokumentasikan alasan nilai `selection_objective.success_tolerance_pp` yang sekarang `2.0` hanya placeholder metodologi (2 poin persentase relatif pada konfigurasi dengan success validasi tertinggi di *shortlist*). Ini **bukan** pengujian non-inferiority formal terhadap baseline di luar eksperimen. Setelah ditetapkan, jangan mengubahnya berdasarkan hasil test.

```powershell
python preflight_real.py
python run_experiment.py prepare  --out runs/final_study_01
python run_experiment.py tune     --out runs/final_study_01
python pilot_agent.py --out runs/final_study_01 --n 4 --writes-only
# Tinjau trace, evaluator, penggunaan token dan biaya API dari pilot.
python run_experiment.py validate --out runs/final_study_01
python run_experiment.py test     --out runs/final_study_01
python run_experiment.py report   --out runs/final_study_01
python check_run.py --out runs/final_study_01
```

Pada validation, kandidat shortlist dijalankan pada semua task validation. API bisa menghabiskan biaya ratusan bahkan ribuan panggilan tergantung langkah agent. Pastikan kuota dan billing tersedia sebelum menjalankan. Gunakan nama `--out` **baru** jika mengganti kode, model, konfigurasi, versi data, atau metode.

## Kriteria sebelum mengutip hasil di paper

- `preflight_real.py` lolos, WorkBench berada pada commit `49c7dfd` dengan working tree bersih.
- `test_logic.py` lolos tanpa error dan `pilot_agent.py` berhasil melakukan aksi pada WorkBench sandbox serta mengembalikan evaluator yang benar.
- `validate` menghasilkan `frozen_config.json` setelah semua task dan konfigurasi benar-benar terselesaikan.
- `test` baru dijalankan setelah freeze dan tidak dipakai mengubah algoritma atau memilih parameter.
- `check_run.py` tidak menemukan stage hilang; laporan `report.md`, `manifest*.json`, `test_task_level.csv`, dan log disimpan dan diperiksa manual.
- Bandingkan setidaknya beberapa trace gagal dengan ground truth, periksa salah klasifikasi API/agent, dan dokumentasikan *threats to validity*, nilai threshold, seed, model, versi dataset, serta jumlah run.
- Karena penelitian utama **satu metode tanpa baseline**, laporkan nilai performa dan asosiasi, **jangan** mengklaim metode ini lebih baik dibanding Fixed-k ataupun membuktikan sebab-akibat hanya dari ablation offline.

## Menggabungkan revisi ke GitHub

ZIP ini **tidak menyertakan** hasil lama dari folder `runs/` maupun WorkBench agar tidak menimpa progres kelompokmu. Bandingkan `git diff` dan salin hanya file kode/config/dokumen yang ingin diadopsi. Buat branch kerja baru lalu lakukan pull request atau review bersama anggota kelompok. File tambahan penting: `preflight_real.py`, `README_RISET_REVISI.md`, dan `test_logic.py`.

## Bukti pengujian yang dapat diulang

Di lingkungan pengembangan revisi, `python test_logic.py` lulus **18.664 pemeriksaan mock**, termasuk kasus pinggir dan penolakan hasil tidak lengkap. Pipeline `prepare -> tune -> validate -> test -> report` berhasil secara mock. Integrasi WorkBench/LLM asli tidak teruji di lingkungan ini karena source WorkBench dan kredensial API tidak tersedia. Uji sukses saat mock **tidak** berarti task success nyata akan tinggi.
