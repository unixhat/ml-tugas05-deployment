"""Synthetic report-card data so the public notebook runs without student data.

The real dataset (anonymised grade ledgers of a partner school) is about minors and is never published.
Everything here is random: it has the same columns as the real files, not the same numbers.
Results produced from it are NOT research results.
"""
import numpy as np
import pandas as pd

MAPEL = ["PAI", "PKN", "BIND", "MTK", "IPA", "IPS", "BING", "PJOK", "INF", "SENI", "BJAWA", "BARAB", "NU"]
KKM = {"PAI": 73, "NU": 70, "PKN": 65, "BIND": 68, "BING": 61, "BJAWA": 67, "BARAB": 60,
       "MTK": 60, "IPA": 65, "IPS": 65, "PJOK": 70, "SENI": 71, "INF": 70}
RUMPUN = {"eksakta": ["MTK", "IPA", "INF"], "sosial": ["IPS", "PKN"],
          "bahasa": ["BIND", "BING", "BJAWA", "BARAB"], "agama": ["PAI", "NU"]}
TAHUN = ["2020/2021", "2021/2022", "2022/2023", "2023/2024", "2024/2025", "2025/2026"]


def leger_sintetis(seed=42):
    """Raw ledger: one row per student per semester, columns as in leger_anon.csv."""
    rng = np.random.default_rng(seed)
    efek_mapel = rng.normal(0, 3, len(MAPEL))
    efek_tahun = rng.normal(0, 2.5, len(TAHUN))
    baris, nomor = [], 0
    # a cohort enters grade 7 in year index k and stays three years (7, 8, 9)
    for k in range(-2, len(TAHUN)):
        n = int(rng.integers(150, 190))
        kemampuan = rng.normal(0, 1, n)
        rombel = rng.choice(list("ABCDE"), n)
        ids = [f"DEMO-{nomor + i:04d}" for i in range(n)]
        nomor += n
        for tingkat in (7, 8, 9):
            t = k + tingkat - 7
            if not 0 <= t < len(TAHUN):
                continue
            drift = rng.normal(0, 0.35, n)          # ability changes a little each year
            kemampuan = kemampuan + drift
            for semester in ("Ganjil", "Genap"):
                nilai = (76 + efek_tahun[t] + efek_mapel + 5 * kemampuan[:, None]
                         + rng.normal(0, 3, (n, len(MAPEL)))).round()
                nilai = np.clip(nilai, 40, 98)
                for i in range(n):
                    if rng.random() < 0.01:          # a student without a ledger this semester
                        continue
                    baris.append([ids[i], TAHUN[t], semester, tingkat, rombel[i], *nilai[i]])
    leger = pd.DataFrame(baris, columns=["Student_ID", "Tahun_Ajaran", "Semester", "Tingkat", "Rombel", *MAPEL])
    # export defects the cleaning step must handle: empty cells exported as 0 and typing errors above 100
    sel = rng.random(leger[MAPEL].shape)
    nilai = leger[MAPEL].to_numpy(copy=True)
    nilai[sel < 0.004] = 0
    nilai[(sel >= 0.004) & (sel < 0.005)] = 770
    leger[MAPEL] = nilai
    return leger


def dataset_model(leger):
    """Feature table as built in Tugas 02 (one row per student per year t, label from odd semester t+1)."""
    df = leger.copy()
    nilai = df[MAPEL]
    th_2223 = (df["Tahun_Ajaran"] == "2022/2023").fillna(False).astype(bool)
    salah_guru = nilai.lt(30).apply(lambda kol: kol & th_2223)
    df[MAPEL] = nilai.where((nilai >= 10) & (nilai <= 100) & ~salah_guru)
    df = df.dropna(subset=["Student_ID"])

    df["rata_semester"] = df[MAPEL].mean(axis=1)
    gj = df[df.Semester == "Ganjil"].set_index(["Student_ID", "Tahun_Ajaran"])
    gp = df[df.Semester == "Genap"].set_index(["Student_ID", "Tahun_Ajaran"])
    per_tahun = df.groupby(["Student_ID", "Tahun_Ajaran"])[MAPEL].mean()

    fitur = pd.DataFrame(index=gj.index)
    fitur["tingkat"] = gj["Tingkat"]
    fitur["rombel"] = gj["Rombel"]
    fitur["rata_ganjil"] = gj["rata_semester"]
    fitur["rata_genap"] = gp["rata_semester"].reindex(fitur.index)
    fitur["tren_semester"] = fitur["rata_genap"] - fitur["rata_ganjil"]
    for nama, kolom in RUMPUN.items():
        fitur[f"rata_{nama}"] = per_tahun.loc[fitur.index, kolom].mean(axis=1)
    pt = per_tahun.loc[fitur.index]
    fitur["nilai_terendah"] = pt.min(axis=1)
    fitur["sebaran_nilai"] = pt.std(axis=1)
    fitur["jml_mapel_bawah_kkm"] = (pt.lt(pd.Series(KKM))).sum(axis=1)
    fitur = fitur.reset_index()
    fitur["persentil_rombel"] = fitur.groupby(["Tahun_Ajaran", "tingkat", "rombel"])["rata_ganjil"].rank(pct=True)
    q1_t = fitur.groupby(["Tahun_Ajaran", "tingkat"])["rata_ganjil"].transform(lambda s: s.quantile(0.25))
    fitur["kuartil_bawah_t"] = (fitur["rata_ganjil"] <= q1_t).astype(int)
    for m in MAPEL:
        fitur[f"mapel_{m.lower()}"] = per_tahun.loc[list(zip(fitur.Student_ID, fitur.Tahun_Ajaran)), m].to_numpy()

    tahun = sorted(df.Tahun_Ajaran.unique())
    berikut = dict(zip(tahun[:-1], tahun[1:]))
    lab = gj.reset_index()[["Student_ID", "Tahun_Ajaran", "Tingkat", "rata_semester"]]
    q1 = lab.groupby(["Tahun_Ajaran", "Tingkat"])["rata_semester"].transform(lambda s: s.quantile(0.25))
    lab["berisiko"] = (lab["rata_semester"] < q1).astype(int)

    data = fitur[fitur.tingkat < 9].copy()
    data["Tahun_t1"] = data["Tahun_Ajaran"].map(berikut)
    data = data.merge(lab.rename(columns={"Tahun_Ajaran": "Tahun_t1", "Tingkat": "tingkat_t1"})
                      [["Student_ID", "Tahun_t1", "tingkat_t1", "berisiko"]],
                      on=["Student_ID", "Tahun_t1"], how="inner")
    return data[data.tingkat_t1 == data.tingkat + 1].drop(columns="tingkat_t1").reset_index(drop=True)


def dataset_model_sintetis(seed=42):
    """Synthetic dataset_model_anon.csv (the input of Tugas 03-05)."""
    return dataset_model(leger_sintetis(seed))


if __name__ == "__main__":
    leger = leger_sintetis()
    data = dataset_model(leger)
    print(leger.shape, data.shape, round(data.berisiko.mean(), 3))
    print(list(data.columns))
