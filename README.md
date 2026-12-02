# Projeto Final CDII (FACOM32701) — Tema 1: BIRCH em Data Streams

**Universidade Federal de Uberlândia — Ciência de Dados II — 2º semestre de 2026**

| Integrante | Matrícula |
|---|---|
| Augusto Idalgo Costa | 12411BSI361 |
| Pedro Henrique Salles | 12421BSI244 |
| Matheus Palmiere Cunha Pereira | 12411BSI309 |
| Rodrigo Martins Souza | 12311BSI263 |

- **Código do grupo:** `CDII-2s2026-T1-BIRCH` (constante `CODIGO_GRUPO` em `facom_stream.py`)
- **Vídeo da parte teórica:** _link do YouTube/Drive_
- **Impressão digital dos streams** (SHA-256 de `X` arredondado a 6 casas + `y`, 16 primeiros hex):
  - sintético (40.000 × 2): `2618b688615e8f1c`
  - Forest Covertype (100.000 × 10, ordem original): `cc783ad8dd90bb30`

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `birch.py` | Implementação do BIRCH do zero (numpy): vetor CF, CF-tree, `learn_one`, `predict_one`, fase global (Ward implementado à mão). Não chama `sklearn.cluster.Birch`. |
| `facom_stream.py` | Geração do stream sintético, leitura do Covertype, normalização incremental (Welford), janelas e impressão digital. |
| `avaliacao.py` | Protocolo de avaliação por janela (ARI, pureza, silhueta, SSE, subclusters, memória com `tracemalloc`, objetos/s) e o adaptador da biblioteca usado só na validação. |
| `pipeline.ipynb` | Pipeline completo, executável do início ao fim (gerado de `pipeline.py` por `py2nb.py`). |
| `results/` | Tabelas (`.csv`), `resumo.json` e figuras (`figs/`). |
| `slides/`, `relatorio/` | PDFs da parte teórica e do relatório técnico. |

## Como reproduzir

```bash
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
python facom_stream.py            # baixa o Covertype e mostra as impressões digitais
jupyter nbconvert --to notebook --execute --inplace pipeline.ipynb
```

O Covertype é baixado pelo `sklearn.datasets.fetch_covtype` na pasta `data/` (cerca de 11 MB). A execução completa leva em torno de 6 minutos num notebook com 8 núcleos. Todas as sementes são fixas (`SEMENTE = 2026` no stream e `random_state=0` no k-means e na silhueta).

## Decisões principais

- **Base real:** os primeiros 100 mil objetos do Covertype, na ordem original do arquivo e só com os 10 atributos contínuos. Os 44 binários são one-hot de duas variáveis categóricas.
- **Base sintética:** 4 blobs gaussianos 2D que se deslocam ao longo do stream (drift gradual) e um 5º cluster que surge em t = 20.000 (evento abrupto).
- **Normalização:** z-score incremental, com média e variância atualizadas só com os objetos já vistos, comparado ao `StandardScaler` ajustado na base inteira.
- **Distância:** euclidiana. É a única em que o vetor CF = (N, LS, SS) é aditivo e dá centroide, raio e diâmetro em O(d).
- **Janelas:** 4.000 objetos no sintético e 5.000 no Covertype. O k-means batch roda em cada janela com k = número de classes presentes nela.
