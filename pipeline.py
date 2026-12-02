# %% [markdown]
# # Projeto Final CDII -- Tema 1: BIRCH em Data Streams
# Pipeline completo da parte pratica: dados e pre-processamento, baseline k-means,
# Experimento 1 (validacao contra `sklearn.cluster.Birch`), Experimento 2
# (sensibilidade ao limiar e ao fator de ramificacao) e conferencia da complexidade.
#
# **Pergunta central:** quanto de qualidade se perde, e quanto de memoria e tempo se
# ganha, ao trocar o k-means batch pelo BIRCH? A complexidade teorica se confirma?

# %%
import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

import facom_stream as fs
from avaliacao import (SklearnBirchStream, baseline_kmeans, kmeans_stream_inteiro,
                       roda_birch, tempo_por_bloco, pico_memoria)
from birch import BIRCH, CF

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
RES, FIG = Path("results"), Path("results/figs")
FIG.mkdir(parents=True, exist_ok=True)
resumo_final = {}

# Parametros fixados (justificados no relatorio)
W_SIN, W_COV = 4_000, 5_000          # tamanho da janela
T_SIN, T_COV, B_PADRAO = 0.10, 1.0, 50

# %% [markdown]
# ## 1. Dados e pre-processamento

# %%
Xs, ys, t_evento = fs.stream_sintetico()
Xc, yc = fs.stream_covertype()
for nome, X, y in [("sintetico", Xs, ys), ("covertype", Xc, yc)]:
    print(f"{nome:10s} {X.shape}  faltantes={int(np.isnan(X).sum())}  "
          f"duplicados={len(X) - len(np.unique(X, axis=0))}  "
          f"classes={np.bincount(y)[np.bincount(y) > 0].tolist()}  "
          f"impressao={fs.impressao_digital(X, y)}")
resumo_final["impressao"] = {"sintetico": fs.impressao_digital(Xs, ys),
                             "covertype": fs.impressao_digital(Xc, yc)}

# %%
desc = pd.DataFrame(Xc, columns=fs.NOMES_COVERTYPE).describe().T.round(1)
desc.to_csv(RES / "covertype_descritiva.csv")
desc

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
sc = ax[0].scatter(Xs[:, 0], Xs[:, 1], c=np.arange(len(Xs)), s=1, cmap="viridis")
plt.colorbar(sc, ax=ax[0], label="ordem de chegada t")
ax[0].set_title("Sintetico: drift gradual (cor = tempo)")
ax[1].scatter(Xs[:, 0], Xs[:, 1], c=ys, s=1, cmap="tab10")
ax[1].set_title(f"Sintetico: classes (5a surge em t={t_evento})")
idx = np.random.default_rng(0).choice(len(Xc), 4000, replace=False)
ax[2].scatter(Xc[idx, 0], Xc[idx, 5], c=yc[idx], s=2, cmap="tab10")
ax[2].set_xlabel("Elevation"); ax[2].set_ylabel("Horiz_Dist_Roadways")
ax[2].set_title("Covertype (amostra de 4000)")
plt.tight_layout(); plt.savefig(FIG / "dispersao.png", dpi=150); plt.show()

# %%
# Distribuicao das classes ao longo do stream real (drift real)
prop = pd.crosstab(np.arange(len(yc)) // W_COV, yc, normalize="index")
prop.plot.area(figsize=(10, 3.2), colormap="tab10", lw=0)
plt.xlabel(f"janela ({W_COV} objetos)"); plt.ylabel("proporcao"); plt.title("Covertype: classes por janela")
plt.legend(title="classe", bbox_to_anchor=(1, 1)); plt.tight_layout()
plt.savefig(FIG / "covertype_classes_janela.png", dpi=150); plt.show()

# %% [markdown]
# ### Normalizacao incremental x StandardScaler na base inteira

# %%
Zs = fs.EscalonadorIncremental().learn_transform_stream(Xs)
Zc = fs.EscalonadorIncremental().learn_transform_stream(Xc)
Gs = StandardScaler().fit_transform(Xs)
Gc = StandardScaler().fit_transform(Xc)

# media estimada incrementalmente da Elevation x media final
esc = fs.EscalonadorIncremental(); hist = []
for i, x in enumerate(Xc):
    esc.learn_one(x)
    if i % 500 == 0:
        hist.append((i, esc.media[0], np.sqrt(esc.m2[0] / max(esc.n - 1, 1))))
hist = np.array(hist)
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(hist[:, 0], hist[:, 1], label="media incremental")
ax.axhline(Xc[:, 0].mean(), c="k", ls="--", label="media da base inteira")
ax.set_xlabel("objetos vistos"); ax.set_ylabel("Elevation"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "normalizacao_incremental.png", dpi=150); plt.show()

linhas = []
for nome, X, y, W, T in [("sintetico", None, ys, W_SIN, T_SIN), ("covertype", None, yc, W_COV, T_COV)]:
    for modo, Z in [("incremental", Zs if nome == "sintetico" else Zc),
                    ("StandardScaler global", Gs if nome == "sintetico" else Gc)]:
        _, r = roda_birch(Z, y, W, T, B_PADRAO, medir_memoria=False)
        linhas.append(dict(base=nome, normalizacao=modo, ari=r["ari"], pureza=r["pureza"],
                           silhueta=r["silhueta"], n_sub_final=r["n_sub_final"]))
tab_norm = pd.DataFrame(linhas).round(3)
tab_norm.to_csv(RES / "normalizacao.csv", index=False)
tab_norm

# %% [markdown]
# ## 2. Baseline batch: k-means em cada janela
# Metrica de distancia: **euclidiana**. O vetor CF so e aditivo e so permite calcular
# centroide, raio e diametro em O(d) para a distancia euclidiana (SS e a soma de
# ||x||^2); usar Manhattan ou cosseno quebraria a propria estrutura do BIRCH. O k-means
# tambem minimiza a soma de quadrados euclidianos, entao a comparacao fica coerente.

# %%
km_s = baseline_kmeans(Zs, ys, W_SIN)
km_c = baseline_kmeans(Zc, yc, W_COV)
km_s.to_csv(RES / "kmeans_janelas_sintetico.csv", index=False)
km_c.to_csv(RES / "kmeans_janelas_covertype.csv", index=False)
km_c.round(3).head()

# %% [markdown]
# ## 3. Experimento 1 -- validacao contra `sklearn.cluster.Birch`
# Mesmo stream, mesma ordem, mesmos T e B. O sklearn recebe os objetos via `partial_fit`
# janela a janela; a fase global da biblioteca usa `AgglomerativeClustering` (Ward).
# Comparamos, por janela, o ARI de cada versao contra as classes e o ARI entre as duas.

# %%
TOL = 0.02
def valida(Z, y, W, T, B):
    nosso = BIRCH(T, B, k=None)
    lib = SklearnBirchStream(T, B)
    linhas = []
    for j, (a, b) in enumerate(fs.janelas(len(Z), W)):
        Zw, yw = Z[a:b], y[a:b]
        k = len(np.unique(yw))
        for x in Zw:
            nosso.learn_one(x); lib.learn_one(x)
        nosso.k = lib.k = k
        nosso.global_clustering(); lib.global_clustering()
        rn, rl = nosso.predict_many(Zw), lib.predict_many(Zw)
        linhas.append(dict(janela=j, sub_nosso=nosso.n_subclusters, sub_lib=lib.n_subclusters,
                           ari_sub_entre=adjusted_rand_score(nosso.predict_subcluster(Zw),
                                                            lib.predict_subcluster(Zw)),
                           ari_entre=adjusted_rand_score(rn, rl),
                           ari_nosso=adjusted_rand_score(yw, rn), ari_lib=adjusted_rand_score(yw, rl)))
    df = pd.DataFrame(linhas)
    df["dif_ari"] = (df.ari_nosso - df.ari_lib).abs()
    return df

val = []
for nome, Z, y, W, Ts in [("sintetico", Zs, ys, W_SIN, [0.05, 0.10, 0.20]),
                          ("covertype", Zc, yc, W_COV, [1.0, 1.5, 2.0])]:
    for T in Ts:
        for B in [10, 50]:
            df = valida(Z, y, W, T, B)
            val.append(dict(base=nome, T=T, B=B, subclusters_iguais=bool((df.sub_nosso == df.sub_lib).all()),
                            ari_sub_entre_min=df.ari_sub_entre.min(), ari_entre_min=df.ari_entre.min(),
                            dif_ari_max=df.dif_ari.max(), ari_nosso=df.ari_nosso.mean(),
                            ari_lib=df.ari_lib.mean(), dentro_tol=bool(df.dif_ari.max() <= TOL)))
tab_val = pd.DataFrame(val).round(4)
tab_val.to_csv(RES / "exp1_validacao.csv", index=False)
tab_val

# %% [markdown]
# ## 4. BIRCH x k-means batch na mesma janela

# %%
bi_s, r_s = roda_birch(Zs, ys, W_SIN, T_SIN, B_PADRAO, base_km=km_s)
bi_c, r_c = roda_birch(Zc, yc, W_COV, T_COV, B_PADRAO, base_km=km_c)
bi_s.to_csv(RES / "birch_janelas_sintetico.csv", index=False)
bi_c.to_csv(RES / "birch_janelas_covertype.csv", index=False)

fig, axs = plt.subplots(2, 4, figsize=(17, 6.5))
for lin, (nome, bi, km, ev) in enumerate([("Sintetico", bi_s, km_s, t_evento // W_SIN),
                                           ("Covertype", bi_c, km_c, None)]):
    for col, met in enumerate(["ari", "pureza", "silhueta"]):
        a = axs[lin, col]
        a.plot(bi.janela, bi[met], "o-", label="BIRCH")
        a.plot(km.janela, km[met], "s--", label="k-means (janela)")
        a.set_title(f"{nome}: {met}"); a.set_xlabel("janela")
        if ev is not None:
            a.axvline(ev, c="r", ls=":", label="evento abrupto")
        a.legend(fontsize=8)
    a = axs[lin, 3]
    a.plot(bi.janela, bi.razao_sse, "o-", c="C2"); a.axhline(1, c="k", ls="--")
    a.set_title(f"{nome}: SSE_BIRCH / SSE_k-means"); a.set_xlabel("janela")
plt.tight_layout(); plt.savefig(FIG / "birch_vs_kmeans_janelas.png", dpi=150); plt.show()

# %%
kmi_s = kmeans_stream_inteiro(Zs, 5)
kmi_c = kmeans_stream_inteiro(Zc, 7)
comp = pd.DataFrame([
    dict(base="sintetico", metodo="BIRCH (stream)", pico_online_MB=r_s["pico_mem_online_MB"], ari=r_s["ari"], pureza=r_s["pureza"],
         silhueta=r_s["silhueta"], razao_sse=r_s["razao_sse"], tempo_s=r_s["tempo_online_s"] + r_s["tempo_global_s"],
         pico_mem_MB=r_s["pico_mem_MB"], n_sub=r_s["n_sub_final"]),
    dict(base="sintetico", metodo="k-means (janela)", ari=km_s.ari.mean(), pureza=km_s.pureza.mean(),
         silhueta=km_s.silhueta.mean(), razao_sse=1.0, tempo_s=km_s.tempo_s.sum()),
    dict(base="sintetico", metodo="k-means (stream inteiro)", tempo_s=kmi_s["tempo_s"], pico_mem_MB=kmi_s["pico_mem_MB"]),
    dict(base="covertype", metodo="BIRCH (stream)", pico_online_MB=r_c["pico_mem_online_MB"], ari=r_c["ari"], pureza=r_c["pureza"],
         silhueta=r_c["silhueta"], razao_sse=r_c["razao_sse"], tempo_s=r_c["tempo_online_s"] + r_c["tempo_global_s"],
         pico_mem_MB=r_c["pico_mem_MB"], n_sub=r_c["n_sub_final"]),
    dict(base="covertype", metodo="k-means (janela)", ari=km_c.ari.mean(), pureza=km_c.pureza.mean(),
         silhueta=km_c.silhueta.mean(), razao_sse=1.0, tempo_s=km_c.tempo_s.sum()),
    dict(base="covertype", metodo="k-means (stream inteiro)", tempo_s=kmi_c["tempo_s"], pico_mem_MB=kmi_c["pico_mem_MB"]),
]).round(3)
comp.to_csv(RES / "comparacao_birch_kmeans.csv", index=False)
comp

# %% [markdown]
# ## 5. Experimento 2 -- sensibilidade ao limiar T e ao fator de ramificacao B

# %%
grade = []
for nome, Z, y, W, km, Ts, T0 in [("sintetico", Zs, ys, W_SIN, km_s, [0.02, 0.05, 0.10, 0.20, 0.30, 0.50], T_SIN),
                                  ("covertype", Zc, yc, W_COV, km_c, [0.75, 1.0, 1.25, 1.5, 2.0, 3.0], T_COV)]:
    for T in Ts:
        _, r = roda_birch(Z, y, W, T, B_PADRAO, base_km=km)
        grade.append(dict(base=nome, variado="T", **r))
    for B in [5, 10, 25, 50, 100]:
        _, r = roda_birch(Z, y, W, T0, B, base_km=km)
        grade.append(dict(base=nome, variado="B", **r))
tab_sens = pd.DataFrame(grade).round(4)
tab_sens.to_csv(RES / "exp2_sensibilidade.csv", index=False)
tab_sens

# %%
fig, axs = plt.subplots(2, 4, figsize=(17, 6.5))
for lin, nome in enumerate(["sintetico", "covertype"]):
    d = tab_sens[(tab_sens.base == nome) & (tab_sens.variado == "T")]
    axs[lin, 0].plot(d.limiar, d.n_sub_final, "o-"); axs[lin, 0].set_yscale("log")
    axs[lin, 0].set_title(f"{nome}: subclusters x T")
    axs[lin, 1].plot(d.limiar, d.ari, "o-", label="ARI"); axs[lin, 1].plot(d.limiar, d.pureza, "s-", label="pureza")
    axs[lin, 1].plot(d.limiar, d.silhueta, "^-", label="silhueta"); axs[lin, 1].legend(fontsize=8)
    axs[lin, 1].set_title(f"{nome}: qualidade x T")
    axs[lin, 2].plot(d.limiar, d.pico_mem_MB, "o-", label="pico memoria (MB)")
    a2 = axs[lin, 2].twinx(); a2.plot(d.limiar, d.obj_por_s / 1000, "s--", c="C1", label="mil obj/s")
    axs[lin, 2].set_title(f"{nome}: memoria e vazao x T"); axs[lin, 2].legend(loc="upper left", fontsize=8)
    a2.legend(loc="upper right", fontsize=8)
    d = tab_sens[(tab_sens.base == nome) & (tab_sens.variado == "B")]
    axs[lin, 3].plot(d.B, d.obj_por_s / 1000, "o-", label="mil obj/s")
    axs[lin, 3].plot(d.B, d.n_sub_final / d.n_sub_final.max() * (d.obj_por_s.max() / 1000), "s--", label="subclusters (escala)")
    axs[lin, 3].set_title(f"{nome}: vazao x B (T fixo)"); axs[lin, 3].legend(fontsize=8)
for a in axs[:, :3].ravel(): a.set_xlabel("limiar T")
for a in axs[:, 3]: a.set_xlabel("B")
plt.tight_layout(); plt.savefig(FIG / "exp2_sensibilidade.png", dpi=150); plt.show()

# %% [markdown]
# ## 6. A complexidade prevista se confirma?
# Teoria: insercao de 1 objeto custa O(B * d * h), com h = altura ~ log_B(m) (m = subclusters);
# espaco O(m * d), com m limitado por T (nao por n). Logo o tempo total deve crescer
# linearmente com n e a memoria deve acompanhar m, nao n.

# %%
blocos = tempo_por_bloco(Zc, T_COV, B_PADRAO)
blocos.to_csv(RES / "tempo_por_bloco_covertype.csv", index=False)
mem = tab_sens[["base", "n_sub_final", "pico_mem_online_MB", "pico_mem_global_MB", "modelo_KB"]]
coef = np.polyfit(mem.n_sub_final, mem.pico_mem_online_MB, 1)          # online: linear em m
r2 = np.corrcoef(mem.n_sub_final, mem.pico_mem_online_MB)[0, 1] ** 2
coef_g = np.polyfit(mem.n_sub_final ** 2, mem.pico_mem_global_MB, 1)    # global: quadratico em m
r2_g = np.corrcoef(mem.n_sub_final ** 2, mem.pico_mem_global_MB)[0, 1] ** 2

fig, axs = plt.subplots(1, 4, figsize=(20, 4))
axs[0].plot(blocos.n, blocos.us_por_obj, ".-"); axs[0].set_title("Covertype: tempo por objeto (us)")
axs[0].set_xlabel("objetos processados")
a2 = axs[0].twinx(); a2.step(blocos.n, blocos.altura, c="C3", where="post"); a2.set_ylabel("altura da arvore", color="C3")
axs[1].plot(blocos.n, blocos.n_sub, c="C2"); axs[1].set_title("Covertype: subclusters x objetos")
axs[1].set_xlabel("objetos processados")
cores = (mem.base == "covertype").map({True: "C1", False: "C0"})
xx = np.linspace(0, mem.n_sub_final.max(), 50)
axs[2].scatter(mem.n_sub_final, mem.pico_mem_online_MB, c=cores); axs[2].plot(xx, np.polyval(coef, xx), "k--")
axs[2].set_title(f"fase online: memoria x m (R2={r2:.3f})"); axs[2].set_xlabel("subclusters m"); axs[2].set_ylabel("MB")
axs[3].scatter(mem.n_sub_final, mem.pico_mem_global_MB, c=cores); axs[3].plot(xx, np.polyval(coef_g, xx ** 2), "k--")
axs[3].set_title(f"fase global (Ward): memoria x m (R2 vs m^2={r2_g:.3f})"); axs[3].set_xlabel("subclusters m"); axs[3].set_ylabel("MB")
plt.tight_layout(); plt.savefig(FIG / "complexidade.png", dpi=150); plt.show()
print(f"online: {coef[0]*1024:.2f} KB por subcluster (R2={r2:.3f}); global: {coef_g[0]*2**20:.1f} bytes por par de subclusters (R2={r2_g:.3f})")

# %% [markdown]
# ## 7. Exemplo numerico passo a passo (usado nos slides)
# d = 2, T = 1.0, B = 2. Chegam x1=(1,2), x2=(2,2), x3=(6,5), x4=(1.5,3), x5=(9,1).
# Com B = 2, a chegada de x5 cria um 3o subcluster na folha -> a folha se divide e a arvore ganha um nivel.

# %%
ex = BIRCH(limiar=1.0, B=2, k=None)
passos = []
for i, x in enumerate([(1, 2), (2, 2), (6, 5), (1.5, 3), (9, 1)], 1):
    ex.learn_one(np.array(x, float))
    for j, s in enumerate(ex.subclusters()):
        passos.append(dict(chegada=f"x{i}={x}", subcluster=j + 1, N=s.n, LS=s.ls.round(2).tolist(),
                           SS=round(s.ss, 2), centroide=s.centroide.round(3).tolist(),
                           raio=round(s.raio(), 3), diametro=round(s.diametro(), 3)))
    passos[-1]["altura_apos"] = ex.altura()
tab_ex = pd.DataFrame(passos)
tab_ex.to_csv(RES / "exemplo_passo_a_passo.csv", index=False)
print("altura final:", ex.altura())
tab_ex

# %%
resumo_final.update(dict(
    birch_sintetico=r_s, birch_covertype=r_c, kmeans_inteiro_sintetico=kmi_s, kmeans_inteiro_covertype=kmi_c,
    kmeans_janela_covertype=dict(ari=km_c.ari.mean(), pureza=km_c.pureza.mean(), silhueta=km_c.silhueta.mean(), tempo_s=km_c.tempo_s.sum()),
    kmeans_janela_sintetico=dict(ari=km_s.ari.mean(), pureza=km_s.pureza.mean(), silhueta=km_s.silhueta.mean(), tempo_s=km_s.tempo_s.sum()),
    memoria_por_subcluster_KB=coef[0] * 1024, r2_memoria=r2, bytes_por_par_global=coef_g[0] * 2**20, r2_memoria_global=r2_g,
    us_por_obj_inicio=blocos.us_por_obj.iloc[:5].mean(), us_por_obj_fim=blocos.us_por_obj.iloc[-5:].mean()))
json.dump(resumo_final, open(RES / "resumo.json", "w"), indent=2, default=float)
print(json.dumps(resumo_final, indent=1, default=float))
