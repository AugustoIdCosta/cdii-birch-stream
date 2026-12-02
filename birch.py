"""
birch.py -- implementacao do BIRCH (CF-tree simplificada) do zero, so com numpy.

Zhang, Ramakrishnan & Livny (1996). BIRCH: an efficient data clustering method
for very large databases. SIGMOD.

Fase online  (learn_one): cada objeto desce a CF-tree pelo subcluster de centroide
                          mais proximo e e absorvido por um subcluster folha se o
                          raio resultante for <= threshold; senao vira um novo
                          subcluster. Nos com mais de B entradas sao divididos.
Fase offline (global_clustering): agrupa os centroides dos subclusters folha em
                          k grupos (Ward aglomerativo implementado aqui).
predict_one: subcluster folha mais proximo -> rotulo global desse subcluster.

Nao usa sklearn.cluster.Birch (nem nenhum outro algoritmo de agrupamento pronto).
"""
from __future__ import annotations

import numpy as np


# ==========================================================================
# Vetor CF = (N, LS, SS)
# ==========================================================================
class CF:
    """Clustering Feature de um subcluster.

    N  -- numero de objetos
    LS -- soma linear dos objetos (vetor d)
    SS -- soma dos quadrados das normas (escalar)  = sum ||x||^2

    Aditividade: CF1 + CF2 = (N1+N2, LS1+LS2, SS1+SS2). Por isso dois subclusters
    podem ser fundidos sem rever os objetos originais.
    """

    __slots__ = ("n", "ls", "ss", "centroide", "norma2", "filho")

    def __init__(self, x: np.ndarray | None = None, d: int | None = None):
        if x is not None:
            self.n = 1
            self.ls = np.array(x, dtype=float)
            self.ss = float(self.ls @ self.ls)
            self.centroide = self.ls.copy()
            self.norma2 = self.ss
        else:
            self.n = 0
            self.ls = np.zeros(d)
            self.ss = 0.0
            self.centroide = np.zeros(d)
            self.norma2 = 0.0
        self.filho: No | None = None          # no filho (apenas em nos internos)

    # ---------------- estatisticas derivadas do CF ----------------
    @staticmethod
    def de_estatisticas(n, ls, ss) -> "CF":
        cf = CF(d=len(ls))
        cf.n, cf.ls, cf.ss = n, np.array(ls, float), float(ss)
        cf.centroide = cf.ls / n
        cf.norma2 = float(cf.centroide @ cf.centroide)
        return cf

    def raio(self) -> float:
        """R = sqrt( SS/N - ||LS/N||^2 ): distancia media dos objetos ao centroide."""
        return float(np.sqrt(max(self.ss / self.n - self.norma2, 0.0)))

    def diametro(self) -> float:
        """D = sqrt( (2 N SS - 2 ||LS||^2) / (N (N-1)) ): distancia media entre pares."""
        if self.n < 2:
            return 0.0
        v = (2 * self.n * self.ss - 2 * float(self.ls @ self.ls)) / (self.n * (self.n - 1))
        return float(np.sqrt(max(v, 0.0)))

    # ---------------- aditividade ----------------
    def somar(self, outro: "CF") -> None:
        self.n += outro.n
        self.ls = self.ls + outro.ls
        self.ss += outro.ss
        self.centroide = self.ls / self.n
        self.norma2 = float(self.centroide @ self.centroide)

    def tenta_absorver(self, outro: "CF", limiar: float) -> bool:
        """Funde ``outro`` se o raio do CF resultante for <= limiar."""
        n = self.n + outro.n
        ls = self.ls + outro.ls
        ss = self.ss + outro.ss
        c = ls / n
        c2 = float(c @ c)
        if ss / n - c2 <= limiar * limiar:
            self.n, self.ls, self.ss, self.centroide, self.norma2 = n, ls, ss, c, c2
            return True
        return False


# ==========================================================================
# No da CF-tree
# ==========================================================================
class No:
    """No da arvore: ate B entradas CF. Em folhas, cada entrada e um subcluster;
    em nos internos, cada entrada resume (soma) todo o seu filho."""

    __slots__ = ("folha", "entradas", "C", "C2", "B", "ant", "prox")

    def __init__(self, folha: bool, B: int, d: int):
        self.folha = folha
        self.B = B
        self.entradas: list[CF] = []
        # centroides e normas^2 guardados em matriz para buscar o mais proximo
        # de forma vetorizada (B+1 linhas porque o no pode estourar em 1).
        self.C = np.zeros((B + 1, d))
        self.C2 = np.zeros(B + 1)
        self.ant: No | None = None   # lista ligada de folhas
        self.prox: No | None = None

    def adiciona(self, cf: CF) -> None:
        i = len(self.entradas)
        self.entradas.append(cf)
        self.C[i] = cf.centroide
        self.C2[i] = cf.norma2

    def atualiza(self, i: int) -> None:
        self.C[i] = self.entradas[i].centroide
        self.C2[i] = self.entradas[i].norma2

    def mais_proximo(self, cf: CF) -> int:
        m = len(self.entradas)
        # ||c_i - x||^2 = ||c_i||^2 - 2 c_i.x + ||x||^2  (o ultimo termo e constante)
        return int(np.argmin(self.C2[:m] - 2.0 * (self.C[:m] @ cf.centroide)))

    def insere(self, cf: CF, limiar: float) -> bool:
        """Insere ``cf`` na subarvore. Retorna True se este no estourou (> B)."""
        if not self.entradas:
            self.adiciona(cf)
            return False

        i = self.mais_proximo(cf)
        alvo = self.entradas[i]

        if alvo.filho is not None:                       # no interno: desce
            estourou = alvo.filho.insere(cf, limiar)
            if not estourou:
                alvo.somar(cf)                           # atualiza o CF do caminho
                self.atualiza(i)
                return False
            # filho estourou: troca a entrada por duas novas
            novo1, novo2 = dividir(alvo.filho, self.B)
            self.entradas[i] = novo1
            self.atualiza(i)
            self.adiciona(novo2)
            return len(self.entradas) > self.B

        # folha: tenta absorver no subcluster mais proximo
        if alvo.tenta_absorver(cf, limiar):
            self.atualiza(i)
            return False
        self.adiciona(cf)                                # novo subcluster
        return len(self.entradas) > self.B


def dividir(no: No, B: int) -> tuple[CF, CF]:
    """Divide um no cheio: o par de entradas mais distante vira semente e cada
    entrada vai para a semente mais proxima. Devolve os 2 CFs-resumo dos novos nos."""
    d = no.C.shape[1]
    n1, n2 = No(no.folha, B, d), No(no.folha, B, d)
    e1, e2 = CF(d=d), CF(d=d)
    e1.filho, e2.filho = n1, n2

    if no.folha:                                         # mantem a lista ligada
        if no.ant is not None:
            no.ant.prox = n1
        n1.ant, n1.prox = no.ant, n2
        n2.ant, n2.prox = n1, no.prox
        if no.prox is not None:
            no.prox.ant = n2

    m = len(no.entradas)
    C, C2 = no.C[:m], no.C2[:m]
    dist = C2[:, None] - 2.0 * (C @ C.T) + C2[None, :]
    np.maximum(dist, 0, out=dist)
    np.fill_diagonal(dist, 0.0)
    a, b = np.unravel_index(int(np.argmax(dist)), dist.shape)
    vai_para_1 = dist[a] < dist[b]
    vai_para_1[a] = True

    for j, cf in enumerate(no.entradas):
        if vai_para_1[j]:
            n1.adiciona(cf)
            e1.somar(cf)
        else:
            n2.adiciona(cf)
            e2.somar(cf)
    return e1, e2


# ==========================================================================
# Ward aglomerativo (fase global), implementado do zero
# ==========================================================================
def ward(centros: np.ndarray, k: int, pesos: np.ndarray | None = None) -> np.ndarray:
    """Ward aglomerativo sobre ``centros`` ate restarem ``k`` grupos.

    Custo de fundir A e B = nA nB / (nA + nB) * ||cA - cB||^2 (aumento do SSE).
    ``pesos`` = tamanhos iniciais; None -> todos 1 (mesma convencao do sklearn,
    que agrupa os centroides sem peso). Com pesos=N dos CFs o criterio passa a
    ser o aumento real do SSE dos objetos.
    Usa vetor de vizinho mais proximo por linha: O(m^2) memoria, ~O(m^2) tempo tipico.
    """
    m = len(centros)
    if m <= k:
        return np.arange(m)
    c = centros.astype(float).copy()
    w = np.ones(m) if pesos is None else pesos.astype(float).copy()
    ativo = np.ones(m, dtype=bool)
    grupo = np.arange(m)

    def custo_linha(r):
        d2 = ((c - c[r]) ** 2).sum(1)
        v = w * w[r] / (w + w[r]) * d2
        v[~ativo] = np.inf
        v[r] = np.inf
        return v

    D = np.full((m, m), np.inf)
    for r in range(m):
        D[r] = custo_linha(r)
    nn = D.argmin(1)
    nnd = D[np.arange(m), nn]

    for _ in range(m - k):
        r = int(np.argmin(nnd))
        s = int(nn[r])
        if s < r:
            r, s = s, r
        # funde s em r
        c[r] = (w[r] * c[r] + w[s] * c[s]) / (w[r] + w[s])
        w[r] += w[s]
        ativo[s] = False
        grupo[grupo == s] = r
        D[s, :] = np.inf
        D[:, s] = np.inf
        nnd[s] = np.inf
        D[r] = custo_linha(r)
        D[:, r] = D[r]
        nn[r] = int(np.argmin(D[r]))
        nnd[r] = D[r, nn[r]]
        # linhas cujo vizinho era r ou s precisam ser recalculadas
        afetadas = np.where(ativo & ((nn == r) | (nn == s)))[0]
        for q in afetadas:
            if q == r:
                continue
            nn[q] = int(np.argmin(D[q]))
            nnd[q] = D[q, nn[q]]
        # para as demais, r pode ter ficado mais perto
        melhor = ativo & (D[:, r] < nnd)
        nn[melhor] = r
        nnd[melhor] = D[melhor, r]
    _, rotulos = np.unique(grupo, return_inverse=True)
    return rotulos


# ==========================================================================
# Modelo
# ==========================================================================
class BIRCH:
    """BIRCH incremental com interface learn_one / predict_one.

    Parametros
    ----------
    limiar   : T, raio maximo de um subcluster folha.
    B        : fator de ramificacao (max. de entradas por no).
    k        : numero de clusters da fase global (None = cada subcluster e um cluster).
    ponderado: se True, o Ward global usa N de cada CF como peso.
    """

    def __init__(self, limiar: float = 0.5, B: int = 50, k: int | None = 3,
                 ponderado: bool = False):
        self.limiar = limiar
        self.B = B
        self.k = k
        self.ponderado = ponderado
        self.raiz: No | None = None
        self.n_vistos = 0
        self._centros = None      # centroides dos subclusters (apos global)
        self._rot_sub = None      # rotulo global de cada subcluster

    # ---------------- fase online ----------------
    def learn_one(self, x) -> "BIRCH":
        x = np.asarray(x, dtype=float)
        if self.raiz is None:
            self.raiz = No(True, self.B, len(x))
        cf = CF(x)
        if self.raiz.insere(cf, self.limiar):            # raiz estourou: cresce 1 nivel
            e1, e2 = dividir(self.raiz, self.B)
            nova = No(False, self.B, len(x))
            nova.adiciona(e1)
            nova.adiciona(e2)
            self.raiz = nova
        self.n_vistos += 1
        self._centros = None                             # modelo global fica desatualizado
        return self

    def learn_many(self, X) -> "BIRCH":
        for x in X:
            self.learn_one(x)
        return self

    # ---------------- inspecao da arvore ----------------
    def subclusters(self) -> list[CF]:
        """Subclusters folha (percurso em profundidade, esquerda -> direita)."""
        out, pilha = [], [self.raiz]
        while pilha:
            no = pilha.pop()
            if no.folha:
                out.extend(no.entradas)
            else:
                pilha.extend(e.filho for e in reversed(no.entradas))
        return out

    @property
    def n_subclusters(self) -> int:
        return len(self.subclusters())

    def altura(self) -> int:
        h, no = 1, self.raiz
        while not no.folha:
            no = no.entradas[0].filho
            h += 1
        return h

    def tamanho_bytes(self) -> int:
        """Memoria dos dados do modelo: (d + 2) floats por entrada de cada no."""
        total, pilha = 0, [self.raiz]
        while pilha:
            no = pilha.pop()
            total += no.C.nbytes + no.C2.nbytes
            for e in no.entradas:
                total += e.ls.nbytes + e.centroide.nbytes + 16
                if e.filho is not None:
                    pilha.append(e.filho)
        return total

    # ---------------- fase offline ----------------
    def global_clustering(self) -> "BIRCH":
        subs = self.subclusters()
        self._centros = np.array([s.centroide for s in subs])
        if self.k is None:
            self._rot_sub = np.arange(len(subs))
        else:
            pesos = np.array([s.n for s in subs]) if self.ponderado else None
            self._rot_sub = ward(self._centros, self.k, pesos)
        self._c2 = (self._centros ** 2).sum(1)
        return self

    def _garante_global(self):
        if self._centros is None:
            self.global_clustering()

    def predict_subcluster(self, X) -> np.ndarray:
        self._garante_global()
        X = np.atleast_2d(np.asarray(X, float))
        return np.argmin(self._c2[None, :] - 2.0 * X @ self._centros.T, axis=1)

    def predict_one(self, x) -> int:
        return int(self._rot_sub[self.predict_subcluster(x)[0]])

    def predict_many(self, X) -> np.ndarray:
        return self._rot_sub[self.predict_subcluster(X)]
