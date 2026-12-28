# Tabel hasil notebook

Semua CSV di sini ditulis oleh notebook. Kalau notebook dijalankan ulang, file-nya ditimpa. Angka resmi tiap run tetap di `results/runs/*.json`; tabel di sini adalah olahan dan diagnosis dari run atau dari data.

Struktur: `<fase>/<maksud>/<nama>.csv`. Kolom "Sel" menunjuk nomor sel kode di notebook (sel markdown tidak dihitung). **Ringkas** berarti bisa langsung dibaca; **rinci** berarti data per baris atau per sel untuk diolah lagi.

## `eda/`: notebook `01_eda.ipynb`

### `eda/profil_dataset/`: bahan Bab 3

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `tabel_3_1_profil.csv` | 29 | Tabel 3.1: jumlah ulasan, pengguna, item, kriteria, sparsity, pasangan duplikat, sebaran ulasan per pengguna dan per item | ringkas |
| `tabel_3_2_distribusi.csv` | 30 | Tabel 3.2: jumlah dan persen rating 1–5 per kolom (overall dan tiap kriteria), rata-rata, modus | ringkas |
| `korelasi.csv` | 31 | korelasi Pearson dan Spearman antar-kriteria dan dengan overall, per dataset | ringkas |

### `eda/duplikat_itmrec/`: bahan butir A (satu rating per pasangan pengguna–item)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `itmrec_blok_konteks.csv` | 21 | blok baris berurutan di `ratings.csv` yang punya konteks (Class/Semester/Lockdown) sama | rinci |
| `itmrec_konteks_per_pengguna.csv` | 22 | jumlah pengguna per kombinasi konteks yang pernah mereka alami | ringkas |
| `itmrec_pasangan_duplikat.csv` | 23–24 | setiap pasangan duplikat, kedua entri berdampingan (`_1`, `_2`) | rinci |
| `itmrec_baris_dibuang.csv` | 25 | baris yang dibuang oleh aturan butir A, dengan posisi baris aslinya di file mentah | rinci |

## `fase2/`: notebook `02_masking.ipynb`

### `fase2/cek_masking_split/`: apakah mask dan split sudah benar

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `realisasi_masking.csv` | 2 | per (dataset, p, seed): sparsity S_c tiap kriteria dan porsi *partial preference* yang terjadi, dibandingkan dengan teori Persamaan 3.1 (skor z) | ringkas |
| `split_stratifikasi.csv` | 4 | per split train/val/test: ukuran, proporsi kelas overall 1–5, simpangan dari proporsi total, jumlah pengguna/item baru (*cold-start*) | ringkas |

### `fase2/urutan_kriteria/`: bahan titik rawan 5

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `urutan_kriteria_train.csv` | 5 | urutan kriteria menurut aturan `sparsity` (S_c di train) dan seberapa tipis selisih skornya | ringkas |
| `urutan_kriteria_train_corr.csv` | 6 | urutan menurut aturan `corr_overall` (Spearman dengan overall di train). **Aturan yang dipakai**; dibaca juga oleh `03_cek_rnb` Sel 1 | ringkas |

## `fase3/`: notebook `03_cek_rnb.ipynb`, semua pada validation

### `fase3/cek_kode/`: pemeriksaan bahwa kode benar (kolom lolos/tidak)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `cek_dasar.csv` | 3 | invarian tiap metode imputasi (sel teramati tidak berubah, nilai bulat 1–5, dsb.), urutan RNB sama dengan Fase 2, θ = 0 menerima semua prediksi | ringkas |
| `cek_silang_json.csv` | 4 | angka run CLI di `results/runs/*.json` (seed 42) dicocokkan dengan hitungan notebook Sel 3 | ringkas |
| `cek_silang_json_b1.csv` | 8 | sama, untuk run B1 (θ dan MAE dari JSON vs kurva Sel 7) | ringkas |
| `cek_varian_cadangan.csv` | 10 | cek kode varian cadangan baru (`user_mean`, `nb`, `nb_ct`), misalnya `nb_ct` dengan θ = 0 sama dengan NB biasa | ringkas |

### `fase3/imputasi_dasar/`: mean vs NB biasa vs RNB θ = 0 (tanpa CT)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `imputasi_val_dasar.csv` | 3 | MAE imputasi tiap metode (mean, mean dibulatkan, NB, RNB θ = 0), total dan per kriteria. Dibaca lagi oleh Sel 4 dan 7 | ringkas |
| `rnb0_posisi_val.csv` | 3 | MAE RNB θ = 0 per posisi kriteria dalam urutan (bukti *error propagation*) | ringkas |
| `nb_vs_rnb_kelompok.csv` | 5 | MAE NB vs RNB per kriteria, dipisah menurut kelompok baris (semua, kriteria lain teramati, ada yang diimputasi) | ringkas |
| `nb_vs_rnb_overall.csv` | 5 | sama, dipisah menurut nilai overall 1–5 | ringkas |
| `sebaran_isi_nb_rnb.csv` | 5 | sebaran nilai 1–5 yang diisi NB dan RNB dibanding nilai teramati | ringkas |

### `fase3/ct_cadangan_mean/`: CT sesuai rancangan proposal (cadangan = rata-rata global dibulatkan)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rnb0_conf_val.csv` | 6 | keyakinan max P(y\|x) RNB θ = 0 untuk setiap sel ter-masking | rinci |
| `rnb0_conf_ringkas.csv` | 6 | porsi prediksi dengan keyakinan ≥ 0,4 … ≥ 0,9 per kriteria; dasar memilih grid θ | ringkas |
| `ct_kurva_val.csv` | 7 | MAE imputasi dan porsi diterima untuk setiap θ (grid config dan grid lebar) | rinci |
| `ct_terima_val.csv` | 7 | per θ dan kriteria: MAE prediksi yang diterima vs MAE cadangan yang menggantikannya | rinci |
| `ct_pilihan_theta.csv` | 7 | θ terbaik dari grid config dan grid lebar, dibanding RNB θ = 0, NB, dan mean | ringkas |
| `ct_kriteria_pertama_val.csv` | 9 | CT θ = 0,70 di kriteria pertama: MAE prediksi yang diterima, MAE prediksi RNB yang ditolak, MAE cadangan μ_c, dan rata-rata overall kedua kelompok | ringkas |

### `fase3/varian_cadangan/`: varian cadangan dari bimbingan 20/11/2026

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `varian_cadangan_val.csv` | 11 | semua varian (RNB+CT mean/user/NB, NB+CT user) per (dataset, p, seed): MAE imputasi, porsi diterima, MAE cadangan, MAE dan F1 overall | rinci |
| `varian_cadangan_ringkas_imputasi.csv` | 11 | MAE imputasi rata-rata ± simpangan 5 seed, satu kolom per varian | ringkas |
| `varian_cadangan_ringkas_overall.csv` | 11 | sama, untuk MAE overall | ringkas |
| `varian_cadangan_ringkas_mae_cadangan.csv` | 11 | sama, untuk MAE nilai cadangan saja | ringkas |
| `diag_cadangan_sel.csv` | 12 | setiap sel yang ditolak CT (θ = 0,70): nilai asli dan isi dari cadangan global, per pengguna, dan NB | rinci |
| `diag_cadangan_per_n_user.csv` | 12 | error ketiga cadangan menurut jumlah rating pengguna di train | ringkas |
| `diag_cadangan_per_overall.csv` | 12 | error ketiga cadangan menurut nilai overall | ringkas |

## `fase4/`: notebook `04_cek_rsvd.ipynb`

### `fase4/rsvd_paper_vs_grid/`: grid RSVD proposal vs setting tetap [4] (butir F)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 2 | per (dataset, p, seed, metode, setting RSVD): MAE kriteria rata-rata dan per kriteria, MAE overall, Macro F1 lima kelas dan biner (ambang 3, 4), waktu RSVD | rinci |
| `ringkasan.csv` | 2 | rata-rata 5 seed untuk grid dan paper, plus jumlah seed (dari 5) setting paper lebih baik | ringkas |
| `peringkat_metode.csv` | 2 | MAE kriteria NI, Mean, NB, RNB per (dataset, p, setting RSVD) dan metode terbaiknya, seperti Tabel 3 [4] | ringkas |
| `parameter_grid_terpilih.csv` | 3 | `n_factors`, `lr_all`, `reg_all` yang dipilih grid per (dataset, p, seed, metode, kriteria) | rinci |

### `fase4/per_masking/`: hasil per tingkat masking (arahan bimbingan 30/11/2026, butir 4 dan C)

Semua di validation, RSVD grid proposal, agregasi mean, 8 metode imputasi (IMP_none, IMP_mean, IMP_nb, B0, B1, IMP_rnbct_nb, IMP_rnbct_user, IMP_nbct_user).

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 4 | per (dataset, p, seed, metode): θ terpilih, MAE imputasi, MAE kriteria, MAE overall (desimal dan kelas), Macro F1, F1 biner, peringkat metode di dalam seed itu | rinci |
| `ringkasan.csv` | 4 | per (dataset, p, metode): rata-rata dan simpangan baku 5 seed, jumlah seed menjadi terbaik, peringkat rata-rata | ringkas |
| `terbaik.csv` | 4 | per (dataset, p, metrik): metode terbaik, runner-up, selisih, peringkat B1 dan RNB+CT NB | ringkas |
| `diag_sebaran.csv` | 5 | per (dataset, p, metode), 5 seed digabung: rata-rata dan simpangan baku prediksi overall vs nilai asli, min/max, porsi kelas prediksi < 3, bias, MAE | ringkas |
| `diag_per_overall.csv` | 5 | sama, dipecah per nilai overall 1–5, plus sumbangan tiap kelas ke MAE total | ringkas |
| `konstan_rinci.csv` | 6 | tebakan konstan (modus, median, rata-rata overall train) per (dataset, p, seed): MAE, Macro F1, F1 biner | rinci |
| `konstan_ringkasan.csv` | 6 | sama, rata-rata 5 seed | ringkas |
| `konstan_vs_metode.csv` | 6 | per (dataset, p, metrik): tebakan konstan terbaik vs metode terbaik, RNB, B1, dan jumlah metode (dari 8) yang mengalahkannya | ringkas |
| `lampiran_chat_20261202.csv` | 7 | lampiran chat dosen 2/12/2026: MAE imputasi, MAE overall, Macro F1 untuk 6 metode + tebakan konstan. Pemisah `;`, desimal `,` (untuk Excel versi Indonesia) | ringkas |

## `fase5/`: notebook `05_cek_rf.ipynb`, semua pada validation

### `fase5/rf_vs_mean/`: agregasi RF vs mean untuk tiga varian imputasi

Pasangan dengan imputasi dan RSVD identik: B0–B2 (RNB), B1–Usulan (RNB+CT cadangan mean, varian proposal), IMP_rnbct_nb–Usulan_nb (RNB+CT cadangan NB biasa). RF memakai default proposal (`imputed`, grid 27 kombinasi, pemilihan Macro F1).

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 2 | per (dataset, p, seed, varian, agregasi): θ, MAE overall (desimal dan kelas), Macro F1, F1 biner, porsi prediksi dan label kelas < 3, waktu agregasi, parameter RF terpilih (`rf_*`) | rinci |
| `ringkasan.csv` | 2 | per (dataset, p, varian, agregasi): rata-rata dan simpangan baku 5 seed | ringkas |
| `rf_vs_mean_per_seed.csv` | 2 | per (dataset, p, varian): selisih rata-rata RF − mean dan jumlah seed (dari 5) RF lebih baik, untuk tiap metrik | ringkas |

### `fase5/rf_oof/`: diagnostik butir 2, data latih RF `imputed` vs `rsvd_oof`

Pasangan dengan imputasi dan RSVD identik: B2–B2_oof, Usulan–Usulan_oof, Usulan_nb–Usulan_nb_oof. `rsvd_oof` = RF dilatih dari prediksi RSVD out-of-fold 5-fold di train.

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 3 | per (dataset, p, seed, varian, data latih): MAE, Macro F1, F1 biner, porsi prediksi kelas < 3, porsi prediksi dan label tiap kelas 1–5, parameter RF terpilih | rinci |
| `ringkasan.csv` | 3 | per (dataset, p, varian, data latih): rata-rata dan simpangan baku 5 seed | ringkas |
| `oof_vs_imputed_per_seed.csv` | 3 | per (dataset, p, varian): selisih rata-rata `rsvd_oof` − `imputed` dan jumlah seed (dari 5) `rsvd_oof` lebih baik | ringkas |
| `sebaran_kelas.csv` | 3 | porsi tiap kelas 1–5 yang diprediksi per (dataset, varian, data latih), semua p dan seed digabung | ringkas |

### `fase5/rf_importance/`: permutation importance RF per kriteria (bahan RQ2)

Model RF dilatih ulang dengan `src.run_experiment.rf_inputs` untuk B2, Usulan, Usulan_nb, dan versi `_oof`-nya; prediksinya dicek identik dengan run. Importance = penurunan Macro F1 kalau satu kriteria diacak (10 kali), dihitung di val (input prediksi RSVD) dan di train (input data latih RF).

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 4 | per (dataset, p, seed, config, data val/train, kriteria): importance, simpangan baku antar-pengacakan, Spearman kriteria dengan overall di train | rinci |
| `ringkasan.csv` | 4 | rata-rata per (dataset, data latih, varian, data val/train, kriteria), semua p dan seed | ringkas |

## `val_final/`: notebook `06_val_final.ipynb`, semua pada validation

Run dengan arti konfigurasi sejak 9/12/2026 (bimbingan 8/12): RF dilatih dari rating train sebelum masking, cadangan CT = prediksi NB biasa. `fase5/` berisi hasil arti lama dan tidak ditimpa lagi. Dibekukan 11/12/2026: B2, Usulan, dan Usulan_ctmean di sini masih versi RF `original`; jangan ditimpa.

### `val_final/banding/`: perbandingan konfigurasi setelah keputusan 8/12/2026

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 2 | per (dataset, p, seed, config) untuk 12 konfigurasi: data latih RF, pembulatan, θ, MAE imputasi, MAE kriteria (rata-rata kriteria), MAE overall (desimal dan kelas), Macro F1, F1 biner, porsi prediksi kelas < 3 dan kelas 5 | rinci |
| `ringkasan.csv` | 2 | sama, rata-rata 5 seed per (dataset, p, config) | ringkas |
| `banding.csv` | 2 | per (dataset, p, perbandingan, metrik): rata-rata A dan B, selisih A − B, jumlah seed A lebih baik dan seri. Perbandingan: data latih RF, pembulatan, imputasi vs tanpa imputasi, RF vs mean, efek CT | ringkas |
| `konstan.csv` | 2 | tebakan konstan terbaik per (dataset, p), disalin dari `fase4/per_masking/konstan_ringkasan.csv` sebagai garis acuan | ringkas |
| `pembulatan.csv` | 6 | per (dataset, p, seed, pasangan `_round` vs kembarannya), 90 baris: jumlah sel prediksi RSVD val, jumlah yang tepat x,5 dan dalam 1e-6 dari x,5, prediksi RSVD sama persis, prediksi kelas RF identik (bukti butir G) | rinci |

### `val_final/imputasi_per_kriteria/`: MAE imputasi per kriteria (arahan 8/12/2026)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 3 | per (dataset, p, seed, metode, kriteria): MAE imputasi val untuk mean, NB, RNB, CT(NB), CT(mean) | rinci |
| `ringkasan.csv` | 3 | rata-rata dan simpangan baku 5 seed, peringkat kriteria di dalam metode dan peringkat metode di dalam kriteria | ringkas |

### `val_final/imputasi_vs_akhir/`: apakah imputasi yang lebih baik memberi hasil akhir yang lebih baik

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 4 | per (dataset, p, seed, agregasi, metode): MAE imputasi, MAE overall kelas, Macro F1 | rinci |
| `per_seed.csv` | 4 | per (dataset, agregasi, p, seed): tau Kendall MAE imputasi vs MAE akhir dan vs Macro F1, metode terbaik di imputasi dan di hasil akhir | rinci |
| `ringkasan.csv` | 4 | rata-rata tau dan jumlah seed metode terbaiknya sama, per (dataset, agregasi, p) | ringkas |

### `val_final/korelasi_kriteria/`: korelasi antar-kriteria vs keuntungan RNB

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `per_kriteria.csv` | 5 | per kriteria: Spearman dengan overall, rata-rata Spearman dengan kriteria lain, rata-rata korelasi parsial (overall dikendalikan), keuntungan MAE imputasi RNB atas NB dan CT(NB) atas RNB (rata-rata 3 p). Dari `data/processed` lengkap | ringkas |

## `val_bab4/`: notebook `07_val_bab4.ipynb`, semua pada validation

Run dengan arti konfigurasi sejak 11/12/2026 (bimbingan 11/12): RF dilatih dari hasil imputasi train (`imputed`), pembanding RF dari train ter-masking yang masih bolong (`*_rfmasked`). Tiga imputasi: RNB (B0/B2), CT(NB) (B1/Usulan), CT(mean) (B1_ctmean/Usulan_ctmean). MAE imputasi tetap dari `val_final/imputasi_per_kriteria/`.

### `val_bab4/rating_kriteria/`: Hasil 1, pengaruh imputasi ke prediksi rating kriteria

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 3 | per (dataset, p, seed, imputasi, kriteria): MAE prediksi RSVD val, ditambah baris `(rata-rata)` kriteria, dan penanda imputasi terbaik di seed itu | rinci |
| `ringkasan.csv` | 3 | rata-rata dan simpangan baku 5 seed, jumlah seed tiap imputasi terbaik (seri dihitung menang) | ringkas |

### `val_bab4/rating_overall/`: Hasil 2, pengaruh imputasi ke rating overall

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 4 | per (dataset, p, seed, imputasi, agregasi): MAE overall desimal dan kelas, Macro F1 lima kelas, Macro F1 dua kelas ambang 4 dan 3, porsi prediksi dan porsi asli per kelas. Agregasi `mean`, `rf`, `rf_bolong` | rinci |
| `ringkasan.csv` | 4 | sama, rata-rata 5 seed per (dataset, p, agregasi, imputasi) | ringkas |
| `konstan.csv` | 4 | tebakan konstan (median dan modus overall train), disalin dari `fase4/per_masking/konstan_ringkasan.csv` sebagai garis acuan | ringkas |
| `sebaran_kelas.csv` | 6 | porsi prediksi dan porsi asli per kelas 1–5, rata-rata 5 seed per (dataset, p, agregasi, imputasi) | ringkas |
| `f1_biner_rinci.csv` | 7 | per (dataset, p, seed, imputasi, agregasi, ambang 3/4): Macro F1 dua kelas dari nilai desimal dan dari kelas bulat, porsi diprediksi direkomendasikan (desimal, kelas) dan porsi asli | rinci |
| `f1_biner_kelas_vs_desimal.csv` | 7 | sama, rata-rata 3 p × 5 seed per (dataset, ambang, agregasi, imputasi). **Versi kelas bulat dipakai di Bab 4** (butir H); kolom `f1_bin_t*` di `rinci.csv`/`ringkasan.csv` Sel 4 masih versi desimal | ringkas |

### `val_bab4/banding/`: perbandingan berpasangan

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `banding.csv` | 5 | per (dataset, p, perbandingan, metrik): rata-rata A dan B, selisih A − B, jumlah seed A lebih baik dan seri. Perbandingan: efek CT (CT(NB) dan CT(mean) vs RNB), cadangan (CT(NB) vs CT(mean)), RF vs mean, data latih RF (hasil imputasi vs data bolong) | ringkas |

## `test/`: notebook `08_test_bab4.ipynb`, hasil test final

Membaca 270 run test (12/12/2026, tag `final-config`), kecuali `theta/` yang dari run val karena θ dipilih di validation. Arti konfigurasi sama dengan `val_bab4/`. File berawalan `naskah_tab_` sudah berbentuk tabel Bab 4 (koma desimal, `rata $\pm$ sb` untuk tabel yang memakai simpangan baku), siap disalin ke sel `\seltest`. Gambar di `results/figures/test/` (`.png` dan `.pdf`).

Sejak 14/12/2026 naskah Bab 4 disusun serial (lihat `test_serial/`). Dari folder ini yang masih dipakai naskah: `imputasi/` (Tabel `tab:mae_posisi` dan `tab:ct_theta`; `tab:mae_imputasi` kini dari `test_serial/imputasi/`, angkanya sama), `theta/`, `uji/`, `hipotesis/`, `waktu/`, dan `kelompok_ringkasan.csv` (angka pengguna baru di teks). Tabel `tab:mae_kriteria`, `tab:mae_kelompok`, `tab:hasil_ot`, `tab:hasil_itm`, `tab:f1_biner`, gambar `confusion_p30` dan `permutation_importance_usulan` tidak lagi ada di naskah; nomor tabel pada judul subbagian di bawah ini mengikuti naskah 12/12.

### `test/imputasi/`: Aspek 1, MAE imputasi sel ter-masking di test (Tabel 4.2–4.4)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 2 | per (dataset, p, seed, imputasi): MAE imputasi, jumlah sel, MAE per kriteria. Dari B0, B1, B1_ctmean | rinci |
| `ringkasan.csv` | 2 | rata-rata dan simpangan baku 5 seed | ringkas |
| `naskah_tab_mae_imputasi.csv` | 2 | Tabel `tab:mae_imputasi` | naskah |
| `posisi_rinci.csv`, `posisi_ringkasan.csv` | 2 | MAE per posisi kriteria dalam urutan imputasi; kolom `kriteria` mencatat kriteria di posisi itu (OpenTable posisi 2–3 bergantian Service/Value antar-seed) | rinci / ringkas |
| `naskah_tab_mae_posisi.csv` | 2 | Tabel `tab:mae_posisi` | naskah |
| `ct_rinci.csv`, `ct_ringkasan.csv` | 2 | θ per seed (urutan seed config), porsi prediksi RNB diterima, MAE sel diterima dan sel cadangan (gabungan kriteria, dibobot jumlah sel). Bahan Tabel `tab:ct_theta` | rinci / ringkas |

### `test/theta/`: kurva θ di validation (gambar `kurva_theta_val`)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `kurva_val_rinci.csv` | 8 | per (dataset, p, seed, imputasi, θ): MAE imputasi val dari `theta_table` run val B1/B1_ctmean, RNB θ = 0 dari B0 val, penanda θ terpilih | rinci |
| `kurva_val_ringkasan.csv` | 8 | rata-rata 5 seed dan jumlah seed yang memilih tiap θ | ringkas |

### `test/rating_kriteria/`: Aspek 2, MAE prediksi RSVD di test (Tabel 4.5–4.6)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 3 | per (dataset, p, seed, imputasi, kriteria): MAE RSVD, MAE pasangan dikenal dan baru | rinci |
| `ringkasan.csv` | 3 | rata-rata dan simpangan baku 5 seed, ditambah baris `(rata-rata)` kriteria | ringkas |
| `naskah_tab_mae_kriteria.csv` | 3 | Tabel `tab:mae_kriteria` (baris `(rata-rata)` tambahan, tidak ada di naskah) | naskah |
| `kelompok_ringkasan.csv` | 3 | MAE pasangan yang pengguna **dan** item-nya ada di train vs selainnya (`rsvd.known_pairs`), porsi pasangan baru. Bahan Tabel `tab:mae_kelompok` (baris CT(NB) = Usulan) | ringkas |

### `test/rating_overall/`: Aspek 3, rating overall di test (Tabel 4.7–4.9)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 4 | per (dataset, p, seed, konfigurasi): MAE desimal dan kelas, Macro F1 lima kelas, Macro F1 dua kelas ambang 4 dan 3 dari kelas bulat, porsi prediksi dan asli per kelas. Termasuk tebakan konstan median dan modus overall train per seed | rinci |
| `ringkasan.csv` | 4 | rata-rata dan simpangan baku 5 seed | ringkas |
| `naskah_tab_hasil_opentable.csv`, `naskah_tab_hasil_itmrec.csv` | 4 | Tabel `tab:hasil_ot` dan `tab:hasil_itm`, dengan dua baris konstan (median, modus) | naskah |
| `naskah_tab_f1_biner.csv` | 4 | Tabel `tab:f1_biner` (semua 9 konfigurasi + dua konstan; naskah memakai 6 konfigurasi) | naskah |
| `sebaran_kelas.csv` | 5 | porsi prediksi dan asli per kelas, rata-rata 5 seed per (dataset, konfigurasi, p) | ringkas |
| `confusion_p30.csv` | 9 | confusion matrix B0, B2, Usulan di masking 30%, jumlah 5 seed, dan porsi per baris kelas asli (gambar `confusion_p30`) | rinci |

### `test/uji/` dan `test/hipotesis/`: uji signifikansi dan hipotesis (Tabel 4.10–4.11)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `uji/rinci.csv` | 6 | per (dataset, p, seed, pasangan): p-value dan selisih Wilcoxon (kelas bulat), McNemar eksak, selisih Macro F1 dan CI bootstrap 95%, penanda memihak A (W, M, CI) | rinci |
| `uji/ringkasan.csv`, `uji/naskah_tab_uji.csv` | 6 | jumlah seed memihak A per uji; Tabel `tab:uji` | ringkas / naskah |
| `hipotesis/per_seed.csv`, `per_setting.csv`, `per_dataset.csv` | 6 | keluaran `stats.evaluate_hypotheses` (butir 8) | rinci / ringkas |
| `hipotesis/naskah_tab_hipotesis.csv` | 6 | Tabel `tab:hipotesis` (ya/tidak per tingkat masking, kolom diterima) | naskah |

### `test/waktu/` dan `test/rf_importance/`

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `waktu/rinci.csv`, `waktu/naskah_tab_waktu.csv` | 7 | waktu per tahap konfigurasi Usulan (dari run val, tempat training terjadi) dan waktu evaluasi test dari model tersimpan; Tabel `tab:waktu` | rinci / naskah |
| `rf_importance/rinci.csv` | 10 | permutation importance (penurunan Macro F1, 10 ulangan) RF Usulan dari model tersimpan, di train (fitur hasil imputasi) dan test (fitur prediksi RSVD), dengan Spearman kriteria–overall train | rinci |
| `rf_importance/ringkasan.csv` | 10 | rata-rata 5 seed per (dataset, data, kriteria, p) (gambar `permutation_importance_usulan`) | ringkas |

## `test_serial/`: notebook `09_test_serial.ipynb`, Bab 4 versi serial (14/12/2026)

Struktur Bab 4 dari chat Pembimbing 1 14/12/2026: imputasi terbaik dipilih dulu (ITMRec RNB, OpenTable RNB + CT + NB), lalu dibandingkan dengan tanpa imputasi pada agregasi mean dan RF. Membaca 210 run test: B0, B1, B1_ctmean, B2, Usulan (tag `final-config`) dan IMP_none, IMP_none_rfmasked (tag `final-config-tanpa-imputasi`). MAE di sini selalu MAE kelas; F1 (5) = Macro F1 lima kelas, F1 (2) = Macro F1 dua kelas ambang 4 dari kelas bulat. File `*_excel.csv` berisi tabel yang sama dengan pemisah `;` dan encoding utf-8-sig untuk dibuka di Excel. Sel 1 hanya memeriksa run (jumlah, spec, baris test sama, RSVD IMP_none = IMP_none_rfmasked) dan tidak menulis CSV.

### `test_serial/imputasi/`: Hasil Imputasi, Subbab 4.2.1 (Tabel 4.2)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 2 | per (dataset, p, seed, imputasi): MAE imputasi. RNB dari B0, RNB + CT + NB dari B1, RNB + CT + Mean dari B1_ctmean | rinci |
| `ringkasan.csv` | 2 | rata-rata dan simpangan baku 5 seed (nilai sama dengan `test/imputasi/ringkasan.csv`) | ringkas |
| `tabel_kinerja_imputasi.csv`, `_excel.csv` | 2 | Tabel Kinerja Imputasi format Pembimbing 1 (kolom ITM-Rec dulu), disetujui beliau 14/12 | naskah |

### `test_serial/rekomendasi/`: Hasil Rekomendasi, Subbab 4.2.2 (Tabel 4.6)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rinci.csv` | 3 | per (dataset, imputasi, agregasi, config, p, seed): MAE kelas, F1 (5), F1 (2). Delapan baris sistem: tanpa imputasi (IMP_none_rfmasked, IMP_none) dan imputasi terpilih (OpenTable Usulan, B1; ITMRec B2, B0) | rinci |
| `ringkasan.csv` | 3 | rata-rata dan simpangan baku 5 seed | ringkas |
| `tabel_kinerja_rekomendasi.csv`, `_excel.csv` | 3 | Tabel Kinerja Rekomendasi. Baris tebakan konstan (median overall train) masih ada di CSV, tetapi tidak dipakai naskah (chat 14/12) | naskah |

### `test_serial/analisis/`: bahan analisis 4.2.2 dan 4.3 (Tabel 4.5 dan 4.7)

| File | Sel | Isi | Jenis |
| --- | --- | --- | --- |
| `rsvd_kriteria_rinci.csv` | 4 | per (dataset, p, seed, imputasi, kriteria): MAE prediksi RSVD di test, tanpa imputasi (IMP_none) vs imputasi terpilih (B1/B0) | rinci |
| `rsvd_kriteria_ringkasan.csv` | 4 | rata-rata 5 seed per kriteria (simpangan baku dihitung dari `rinci`) | ringkas |
| `rsvd_rata_ringkasan.csv` | 4 | MAE RSVD rata-rata kriteria, rata-rata dan simpangan baku 5 seed. Baris Rata-rata Tabel `tab:mae_rsvd` | ringkas |
| `rsvd_sebaran_rinci.csv`, `rsvd_sebaran_ringkasan.csv` | 4 | simpangan baku, minimum, maksimum prediksi RSVD per kriteria dan simpangan baku rating asli test; ringkasan dirata-ratakan atas kriteria dan seed | rinci / ringkas |
| `sebaran_kelas_rinci.csv`, `sebaran_kelas_ringkasan.csv` | 4 | porsi kelas prediksi overall dan recall per kelas untuk delapan baris sistem, ditambah baris kelas asli. Tabel `tab:sebaran_kelas` memakai p = 30% | rinci / ringkas |
