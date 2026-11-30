import pandas as pd
import numpy as np

df_inclusion = pd.read_csv("dataset/INCLUSION.csv")
df_randomization = pd.read_csv("dataset/RANDOMIZATION.csv")
df_admission = pd.read_csv("dataset/ADMISSION.csv")
df_baseline = pd.read_csv("dataset/BASELINE_CLIN.csv")
df_vital = pd.read_csv("dataset/VITAL_STATUS.csv")
df_biology = pd.read_csv("dataset/BIOLOGY.csv")
df_sofa = pd.read_csv("dataset/SOFA.csv")
df_kydney = pd.read_csv("dataset/KIDNEY_FAILURE.csv")
df_nosocomial = pd.read_csv("dataset/NOSOCOMIAL.csv")

print(df_admission.head())

df_year_birth = df_inclusion[["SUBJID","BIRTH","SEX"]]

dfs = [
    df_year_birth,
    df_randomization,
    df_admission,
    df_baseline,
    df_vital,
    df_biology,
    df_sofa,
    df_kydney,
    df_nosocomial]

df_final = pd.concat(
    [df.drop(columns=["Unnamed: 0","SURNAME","NAME", "RANDO_DATE", "ARM", "SOFA_respiratory_D7", "SOFA_haematologic_D7", "SOFA_hepatic_D7", "SOFA_cardiovasc_D7", "SOFA_neurologic_D7", "SOFA_renal_D7"],  errors="ignore").set_index("SUBJID") for df in dfs],
    axis=1
).reset_index()

df_final = df_final.drop(columns=df_final.columns[df_final.columns.str.startswith(("RRT_DATE_", "DEATH_DATE_", "VISIT_DATE_D", "VITAL_STATUS_D", "RRT_YN_D"))])
df_final.to_csv("df_final.csv", index=False)

