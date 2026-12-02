"""
facom_stream.py -- geracao/leitura dos streams usados no projeto (Tema 1 - BIRCH).

O enunciado pede um arquivo ``facom_stream.py`` versionado junto com o codigo.
Ele concentra TUDO o que define o stream, para que qualquer pessoa reproduza
exatamente a mesma sequencia de objetos:

* ``stream_sintetico``  -- blobs gaussianos com drift gradual + evento abrupto;
* ``stream_covertype``  -- base real Forest Covertype, na ordem original do arquivo;
* ``EscalonadorIncremental`` -- normalizacao z-score online (Welford), sem dados futuros;
* ``impressao_digital`` -- hash SHA-256 do stream (X, y) para conferir reprodutibilidade;
* ``janelas``           -- particiona o stream em janelas consecutivas (tumbling windows).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

CODIGO_GRUPO = "CDII-2s2026-T1-BIRCH"   # trocar pelo codigo oficial do grupo, se houver
SEMENTE = 2026


# --------------------------------------------------------------------------
# Stream sintetico
# --------------------------------------------------------------------------
def stream_sintetico(n: int = 40_000, semente: int = SEMENTE):
    """Stream 2D com 4 clusters gaussianos que se deslocam lentamente (drift
    gradual) e um 5o cluster que surge de forma abrupta na metade do stream.

    Retorna X (n, 2), y (n,) e o indice t do evento abrupto.
    """
    rng = np.random.default_rng(semente)
    centros_ini = np.array([[-6.0, -6.0], [6.0, -6.0], [-6.0, 6.0], [6.0, 6.0]])
    deslocamento = np.array([[3.0, 0.0], [0.0, 3.0], [0.0, -3.0], [-3.0, 0.0]])
    desvios = np.array([1.0, 1.2, 0.8, 1.0])
    centro_novo, desvio_novo = np.array([0.0, 0.0]), 0.9
    t_evento = n // 2

    X = np.empty((n, 2))
    y = np.empty(n, dtype=int)
    for t in range(n):
        frac = t / (n - 1)                       # 0 -> 1 ao longo do stream
        ativos = 5 if t >= t_evento else 4
        c = rng.integers(ativos)
        if c < 4:
            centro = centros_ini[c] + frac * deslocamento[c]
            X[t] = centro + rng.normal(0, desvios[c], 2)
        else:
            X[t] = centro_novo + rng.normal(0, desvio_novo, 2)
        y[t] = c
    return X, y, t_evento


# --------------------------------------------------------------------------
# Base real
# --------------------------------------------------------------------------
NOMES_COVERTYPE = [
    "Elevation", "Aspect", "Slope", "Horiz_Dist_Hydrology", "Vert_Dist_Hydrology",
    "Horiz_Dist_Roadways", "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horiz_Dist_Fire_Points",
]


def stream_covertype(n: int = 100_000, data_home: str | None = "data"):
    """Primeiros ``n`` objetos do Forest Covertype NA ORDEM ORIGINAL do arquivo.

    Usa so os 10 atributos continuos; os 44 restantes sao one-hot de 2 variaveis
    categoricas (area selvagem e tipo de solo), em que a distancia euclidiana nao
    faz sentido. A ordem original e mantida porque e a ordem em que as celulas de
    30x30 m foram registradas -- simula a chegada natural dos objetos e preserva
    a mudanca de distribuicao entre regioes (drift real).
    """
    from sklearn.datasets import fetch_covtype

    d = fetch_covtype(data_home=data_home)
    X = d.data[:n, :10].astype(float)
    y = d.target[:n].astype(int)
    return X, y


# --------------------------------------------------------------------------
# Normalizacao incremental
# --------------------------------------------------------------------------
@dataclass
class EscalonadorIncremental:
    """z-score online pelo algoritmo de Welford: media e variancia sao
    atualizadas apenas com os objetos ja vistos (nenhum dado futuro)."""

    n: int = 0
    media: np.ndarray | None = None
    m2: np.ndarray | None = None

    def learn_one(self, x: np.ndarray) -> None:
        if self.media is None:
            self.media = np.zeros_like(x, dtype=float)
            self.m2 = np.zeros_like(x, dtype=float)
        self.n += 1
        delta = x - self.media
        self.media += delta / self.n
        self.m2 += delta * (x - self.media)

    def transform_one(self, x: np.ndarray) -> np.ndarray:
        if self.n < 2:
            return np.zeros_like(x, dtype=float)
        desvio = np.sqrt(self.m2 / (self.n - 1))
        desvio[desvio == 0] = 1.0
        return (x - self.media) / desvio

    def learn_transform_stream(self, X: np.ndarray) -> np.ndarray:
        """Aplica learn_one + transform_one objeto a objeto (ordem do stream)."""
        Z = np.empty_like(X, dtype=float)
        for i, x in enumerate(X):
            self.learn_one(x)
            Z[i] = self.transform_one(x)
        return Z


# --------------------------------------------------------------------------
# Utilitarios
# --------------------------------------------------------------------------
def impressao_digital(X: np.ndarray, y: np.ndarray) -> str:
    """SHA-256 (16 primeiros hex) de X arredondado a 6 casas + y."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.round(X, 6)).tobytes())
    h.update(np.ascontiguousarray(y.astype(np.int64)).tobytes())
    return h.hexdigest()[:16]


def janelas(n: int, tamanho: int):
    """Gera (inicio, fim) de janelas consecutivas sem sobreposicao."""
    for ini in range(0, n, tamanho):
        yield ini, min(ini + tamanho, n)


if __name__ == "__main__":
    Xs, ys, te = stream_sintetico()
    print("sintetico ", Xs.shape, "evento em t =", te, "->", impressao_digital(Xs, ys))
    Xr, yr = stream_covertype()
    print("covertype ", Xr.shape, "->", impressao_digital(Xr, yr))
