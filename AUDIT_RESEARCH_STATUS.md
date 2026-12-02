# Research Readiness Audit

Tanggal: 1 Desember 2026
Sumber: repository `rachelldhia/Domain-Aware-Adaptive-K-Tool` pada commit `bb082e2`, dilanjutkan penguatan dari ZIP revisi sebelumnya.

## Hasil yang benar-benar diuji

| Pemeriksaan | Hasil |
| --- | --- |
| Syntax Python (`compileall`) | PASS |
| `test_logic.py`: 18.664 invariant/regression checks pada data mock | PASS |
| Pipeline mock prepare | PASS, 140 validation tasks, 550 test tasks |
| Grid search dan shortlist mock | PASS |
| Validation mock dan freeze config | PASS |
| Final test mock dan report | PASS |
| `check_run.py` membedakan simulasi dari hasil penelitian | PASS |
| WorkBench 2026 aktual dan kompatibilitas integrasi | NOT TESTED, source tidak tersedia secara lokal |
| Model embedding asli dan LLM Gemini | NOT TESTED, dependency/API tidak tersedia |
| Replikasi hasil akademik, kinerja sesungguhnya, dan approval | NOT VERIFIED |

## Perbaikan kode

- Selector: hard constraint min/max, domain expansion fallback, validasi skor finite dan shape.
- Validasi akhir: error API, data task tidak lengkap, token API tidak tersedia, maupun latency tidak valid menyebabkan run gagal sebelum freeze/final report.
- `pd.read_json` yang mengubah `null` menjadi `NaN` ditangani dengan benar, tanpa salah mendeteksi seluruh task sebagai infra-error.
- Pengukuran latency tidak menghitung retrieval dua kali saat objective tuning; biaya prompt preparation dihitung dalam agent latency.
- Pengukuran usage memakai meter per konteks eksekusi, mencegah data tercampur antar instance agent.
- WorkBench commit, working tree, struktur dataset, versi library, kode, config, dan tool catalogue harus cocok sepanjang run.
- Aplikasi `ablation_offline.py` hanya melihat validation set.
- Laporan menjelaskan metode tunggal tidak membuktikan superiority terhadap baseline.

## Risiko residu yang harus diterima dan diuji manusia

1. Kode WorkBench lengkap dan dependency asli belum dapat dijalankan di lingkungan audit. Kompatibilitas `RealAgent` dengan model/provider harus dibuktikan melalui `preflight_real.py` lalu pilot.
2. API provider, kuota, kegagalan jaringan, dan token accounting tidak dapat dijamin tanpa uji nyata. Audit error klasifikasi berdasarkan teks tetap memiliki keterbatasan.
3. Protokol ilmiah, definisi batas keberhasilan `2.0 pp`, kebijakan pengulangan dan interpretasi hipotesis harus disepakati sebelum test set dibuka.
4. Hasil failure analysis berdasarkan write-tools WorkBench merupakan indikator sebagian; read-tool ground truth bukan urutan tool wajib. Analisis trace manual tetap diperlukan.
5. Tidak ada basis untuk klaim `100% aman`, superioritas metode, signifikansi/kelayakan riset, atau jaminan approval dosen sebelum data final diverifikasi.

## Ketentuan kelanjutan

Lakukan percobaan sungguhan pada folder run BARU. Jangan mengubah log, seed, manifest, atau data held-out untuk meningkatkan hasil. Simpan snapshot kode dan laporan sesuai catatan metode.
