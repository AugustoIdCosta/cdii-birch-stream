"""
avaliacao.py -- protocolo de avaliacao comum (por janela) e experimentos.

Por janela de W objetos consecutivos:
  1. o BIRCH aprende os W objetos com learn_one (modelo landmark: acumula todo o historico);
  2. roda a fase global (Ward) com k = no de classes presentes na janela;
  3. rotula os objetos da janela com predict (subcluster mais proximo -> rotulo global);
  4. o k-means batch e ajustado SO nos objetos da janela, com o mesmo k (referencia).
Metricas: ARI, pureza, silhueta (amostra), SSE e razao SSE_stream / SSE_kmeans,
numero de subclusters, memoria (tracemalloc) e objetos/segundo.
"""
from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix

from birch import BIRCH
from facom_stream import janelas

AMOSTRA_SILHUETA = 2000


# --------------------------------------------------------------------------
# Metricas
# --------------------------------------------------------------------------
def pureza(y, rot) -> float:
    cm = contingency_matrix(y, rot)
    return float(cm.max(axis=0).sum() / cm.sum())


def sse(X, rot) -> float:
    """Soma dos quadrados intra-cluster da particao ``rot`` (centroides da propria particao)."""
    total = 0.0
    for c in np.unique(rot):
        P = X[rot == c]
        total += float(((P - P.mean(0)) ** 2).sum())
    return total


def silhueta(X, rot, semente=0) -> float:
    """Silhueta numa amostra fixa da janela; NaN se a amostra tiver um so cluster
    (acontece quando o BIRCH joga quase toda a janela em um unico grupo)."""
    idx = np.random.default_rng(semente).permutation(len(X))[:AMOSTRA_SILHUETA]
    if len(np.unique(rot[idx])) < 2:
        return np.nan
    return float(silhouette_score(X[idx], rot[idx]))


# --------------------------------------------------------------------------
# Baseline batch: k-means em cada janela
# --------------------------------------------------------------------------
def baseline_kmeans(X, y, W, semente=0) -> pd.DataFrame:
    linhas = []
    for j, (a, b) in enumerate(janelas(len(X), W)):
        Xw, yw = X[a:b], y[a:b]
        k = len(np.unique(yw))
        t = time.perf_counter()
        km = KMeans(k, n_init=10, random_state=semente).fit(Xw)
        dt = time.perf_counter() - t
        linhas.append(dict(janela=j, inicio=a, k=k, ari=adjusted_rand_score(yw, km.labels_),
                           pureza=pureza(yw, km.labels_), silhueta=silhueta(Xw, km.labels_),
                           sse=km.inertia_, tempo_s=dt))
    return pd.DataFrame(linhas)


def kmeans_stream_inteiro(X, k, semente=0) -> dict:
    """Custo do batch 'ideal': k-means sobre TODO o stream (precisa guardar tudo)."""
    tracemalloc.start()
    t = time.perf_counter()
    KMeans(k, n_init=10, random_state=semente).fit(X)
    dt = time.perf_counter() - t
    _, pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(tempo_s=dt, pico_mem_MB=(pico + X.nbytes) / 2**20, dados_MB=X.nbytes / 2**20)


# --------------------------------------------------------------------------
# BIRCH por janela
# --------------------------------------------------------------------------
def roda_birch(X, y, W, limiar, B, ponderado=False, base_km: pd.DataFrame | None = None,
               fabrica=None, medir_memoria=True) -> tuple[pd.DataFrame, dict]:
    """Executa o protocolo por janela. ``fabrica`` permite trocar o modelo
    (usado na validacao com a biblioteca). Retorna (df por janela, resumo)."""
    modelo = fabrica() if fabrica else BIRCH(limiar, B, k=None, ponderado=ponderado)
    linhas, t_online = [], 0.0
    for j, (a, b) in enumerate(janelas(len(X), W)):
        Xw, yw = X[a:b], y[a:b]
        k = len(np.unique(yw))
        t = time.perf_counter()
        for x in Xw:
            modelo.learn_one(x)
        dt_on = time.perf_counter() - t
        t_online += dt_on
        modelo.k = k
        t = time.perf_counter()
        modelo.global_clustering()
        dt_off = time.perf_counter() - t
        rot = modelo.predict_many(Xw)
        lin = dict(janela=j, inicio=a, k=k, ari=adjusted_rand_score(yw, rot),
                   pureza=pureza(yw, rot), silhueta=silhueta(Xw, rot), sse=sse(Xw, rot),
                   n_sub=modelo.n_subclusters, altura=modelo.altura(),
                   tempo_online_s=dt_on, tempo_global_s=dt_off,
                   obj_por_s=(b - a) / dt_on, modelo_KB=modelo.tamanho_bytes() / 1024)
        if base_km is not None:
            lin["razao_sse"] = lin["sse"] / base_km.loc[j, "sse"]
        linhas.append(lin)
    df = pd.DataFrame(linhas)

    resumo = dict(limiar=limiar, B=B, n_sub_final=int(df.n_sub.iloc[-1]),
                  altura=int(df.altura.iloc[-1]), ari=df.ari.mean(), pureza=df.pureza.mean(),
                  silhueta=df.silhueta.mean(), obj_por_s=len(X) / t_online,
                  tempo_online_s=t_online, tempo_global_s=df.tempo_global_s.sum(),
                  modelo_KB=df.modelo_KB.iloc[-1])
    if "razao_sse" in df:
        resumo["razao_sse"] = df.razao_sse.mean()
    if medir_memoria:
        on, gl = pico_memoria(X, limiar, B, ponderado)
        resumo["pico_mem_online_MB"], resumo["pico_mem_global_MB"] = on, gl
        resumo["pico_mem_MB"] = max(on, gl)
    return df, resumo


def pico_memoria(X, limiar, B, ponderado=False, k=7) -> tuple[float, float]:
    """Pico de memoria (tracemalloc, MB) separado em duas fases:
    online  = construcao da CF-tree com learn_one  (teoria: O(m d));
    global  = Ward sobre os m subclusters           (matriz m x m: O(m^2)).
    Rodada separada porque o tracemalloc deixa o Python bem mais lento."""
    tracemalloc.start()
    m = BIRCH(limiar, B, k=None, ponderado=ponderado)
    for x in X:
        m.learn_one(x)
    _, pico_on = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    atual, _ = tracemalloc.get_traced_memory()
    m.k = k
    m.global_clustering()
    _, pico_gl = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return pico_on / 2**20, (pico_gl - atual) / 2**20


def tempo_por_bloco(X, limiar, B, bloco=1000) -> pd.DataFrame:
    """Tempo medio por objeto em blocos de ``bloco`` objetos x tamanho da arvore
    (para conferir a complexidade O(B * d * altura) por objeto)."""
    m = BIRCH(limiar, B, k=None)
    linhas = []
    for a, b in janelas(len(X), bloco):
        t = time.perf_counter()
        for x in X[a:b]:
            m.learn_one(x)
        dt = time.perf_counter() - t
        linhas.append(dict(n=b, us_por_obj=1e6 * dt / (b - a), n_sub=m.n_subclusters,
                           altura=m.altura()))
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------
# Adaptador da biblioteca (usado SO na validacao, fora do codigo do algoritmo)
# --------------------------------------------------------------------------
class SklearnBirchStream:
    """Envolve sklearn.cluster.Birch com a mesma interface, alimentando-o com
    partial_fit por janela (para comparar com a implementacao da equipe)."""

    def __init__(self, limiar, B):
        from sklearn.cluster import Birch
        self.m = Birch(threshold=limiar, branching_factor=B, n_clusters=None)
        self.buf, self.k = [], None

    def learn_one(self, x):
        self.buf.append(x)

    def global_clustering(self):
        from sklearn.cluster import AgglomerativeClustering
        if self.buf:
            self.m.partial_fit(np.array(self.buf))
            self.buf = []
        C = self.m.subcluster_centers_
        self.rot_sub = (AgglomerativeClustering(self.k).fit_predict(C)
                        if len(C) > self.k else np.arange(len(C)))
        return self

    def predict_subcluster(self, X):
        from sklearn.metrics import pairwise_distances_argmin
        return pairwise_distances_argmin(X, self.m.subcluster_centers_)

    def predict_many(self, X):
        return self.rot_sub[self.predict_subcluster(X)]

    @property
    def n_subclusters(self):
        return len(self.m.subcluster_centers_)

    def altura(self):
        return np.nan

    def tamanho_bytes(self):
        return np.nan
