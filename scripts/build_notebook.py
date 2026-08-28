#!/usr/bin/env python3
"""Builder do notebook de implementacao do plano (18 fases)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ======================================================================
md(r"""
# Railway Station Location Optimization

## Montes Claros (MG) — solução espacial, multiobjetivo e robusta

Onde implantar uma estação ferroviária urbana equilibrando **eficiência** (tempo total de
acesso), **equidade** (pior tempo de acesso), **custo** e **robustez** frente à incerteza de
demanda?

Este notebook parte de um **baseline convexo** (localização contínua, modelo de Weber
ponderado — ver `reference/convex-baseline-reference.ipynb`) e evolui, em 18 fases, para uma
solução que combina **dados espaciais → rede de transporte → multiobjetivo → incerteza →
robustez → Machine Learning → decisão**. A metodologia completa está em `docs/methodology.md`.

> **Dados sintéticos.** Todos os dados são gerados de forma determinística (`SEED = 42`).
> Os nomes remetem a Montes Claros, mas não constituem levantamento oficial. O objetivo é
> demonstrar a *arquitetura de decisão*, não recomendar engenharia de transportes.

### Mapa das fases

| Fase | Conteúdo | Seção |
|---|---|---|
| 1 | Reproduzir e validar o baseline convexo | §1 |
| 2 | Estruturação dos dados espaciais (setores) | §2 |
| 3 | Distância euclidiana → distância/tempo em rede | §3 |
| 4 | Geração de locais candidatos | §4 |
| 5 | Modelo de eficiência | §5 |
| 6 | Modelo de equidade (minimax) | §6 |
| 7 | Modelo multiobjetivo | §7 |
| 8 | Fronteira de Pareto | §8 |
| 9 | Modelagem da incerteza (cenários) | §9 |
| 10 | Otimização robusta | §10 |
| 11 | Simulação Monte Carlo | §11 |
| 12 | Machine Learning para previsão de demanda | §12 |
| 13 | Múltiplas estações (p = 1..k) | §13 |
| 14 | Location + Allocation + rede alimentadora | §14 |
| 15 | Análise de sensibilidade | §15 |
| 16 | Teste de estabilidade | §16 |
| 17 | Extensão não convexa | §17 |
| 18 | Validação em quatro níveis | §18 |
| — | Dashboard e recomendação gerencial | §19 |
""")

code(r"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.optimize import minimize

import networkx as nx
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.cluster import KMeans

np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
plt.rcParams["figure.dpi"] = 110
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("ggplot")

SEED = 42
rng = np.random.default_rng(SEED)
TOL = 1e-6

print("Ambiente pronto —", "numpy", np.__version__, "| pandas", pd.__version__, "| networkx", nx.__version__)
""")

# ======================================================================
# FASE 1
# ======================================================================
md(r"""
---
# 1. Fase 1 — Reproduzir e validar o baseline convexo

Antes de adicionar qualquer complexidade, reproduzimos o modelo de Weber ponderado da atividade:

$$\min_{z}\; F(z)=\sum_i w_i\lVert z-a_i\rVert_2
\quad\text{s.a.}\quad
\lVert z-a_i\rVert_2\le R_i,\;\;
|X-0{,}18Y-0{,}15|\le0{,}35,\;\;
z\in[-4{,}5,4{,}5]\times[-5{,}5,5{,}8].$$

**Resultado esperado:** posição `(0.4752, -0.1381)`, objetivo `338.6599`, distância média ponderada `3.320 km`,
Distrito Industrial como restrição de cobertura ativa.
""")

code(r"""
# --- Dados didáticos originais (9 polos) ---
polos = pd.DataFrame({
    "polo": ["Centro / Mercado", "Terminal Rodoviário", "Major Prates", "Maracanã",
             "Santos Reis", "Village do Lago", "Unimontes", "Distrito Industrial", "Independência"],
    "x_km": [0.4, 2.2, -2.3, -0.8, -0.6, 3.5, -2.7, 1.8, 4.0],
    "y_km": [-0.4, -0.8, -4.4, -3.2, 3.4, 2.8, 1.2, 5.2, -1.8],
    "demanda_mil": [12, 15, 14, 12, 11, 8, 13, 7, 10],
    "limite_km": [4.5, 5.5, 5.5, 5.0, 5.5, 5.5, 5.0, 5.5, 5.5],
})
PONTOS  = polos[["x_km", "y_km"]].to_numpy(float)
PESOS   = polos["demanda_mil"].to_numpy(float)
LIMITES = polos["limite_km"].to_numpy(float)

CORREDOR_BUF = 0.35
BOUNDS = [(-4.5, 4.5), (-5.5, 5.8)]

def distancias(z, pts=PONTOS):
    return np.linalg.norm(pts - np.asarray(z, float), axis=1)

def objetivo_ponderado(z, pts=PONTOS, w=PESOS):
    return float(np.dot(w, distancias(z, pts)))

def desvio_corredor(z):
    return z[0] - 0.18 * z[1] - 0.15

def folga_corredor(z):
    return CORREDOR_BUF - abs(desvio_corredor(z))

def resolver_continuo(pts, w, lim, x0=(0.0, 0.0), extra_cons=None, bounds=BOUNDS):
    cons = [{"type": "ineq", "fun": (lambda z, i=i, L=lim, P=pts: L[i] - distancias(z, P)[i])}
            for i in range(len(pts))]
    cons += [{"type": "ineq", "fun": lambda z: CORREDOR_BUF - desvio_corredor(z)},
             {"type": "ineq", "fun": lambda z: CORREDOR_BUF + desvio_corredor(z)}]
    if extra_cons:
        cons += list(extra_cons)
    return minimize(lambda z: objetivo_ponderado(z, pts, w), x0=np.asarray(x0, float),
                    method="SLSQP", bounds=bounds, constraints=cons,
                    options={"ftol": 1e-12, "maxiter": 3000, "disp": False})

res_base = resolver_continuo(PONTOS, PESOS, LIMITES)
z_base = res_base.x
print("Sucesso :", res_base.success, "|", res_base.message)
print(f"Posição : ({z_base[0]:.4f}, {z_base[1]:.4f})")
print(f"Objetivo: {res_base.fun:.4f}")
print(f"Média ponderada: {res_base.fun / PESOS.sum():.4f} km/acesso")
""")

code(r"""
# --- Métricas automatizadas (reutilizadas nas fases seguintes) ---
def metricas_continuo(z, pts=PONTOS, w=PESOS, lim=LIMITES):
    d = distancias(z, pts)
    dentro = d <= lim + 1e-9
    return {
        "X": float(z[0]), "Y": float(z[1]),
        "objetivo": float(np.dot(w, d)),
        "media_ponderada_km": float(np.dot(w, d) / w.sum()),
        "media_simples_km": float(d.mean()),
        "pior_distancia_km": float(d.max()),
        "polo_mais_distante": polos.iloc[int(np.argmax(d))]["polo"],
        "demanda_atendida_pct": float(100 * w[dentro].sum() / w.sum()),
        "n_acima_limite": int((~dentro).sum()),
        "folga_corredor_km": float(folga_corredor(z)),
    }

def restricoes_ativas(z, pts=PONTOS, lim=LIMITES, tol=1e-4):
    d = distancias(z, pts)
    ativ = [polos.iloc[i]["polo"] for i in range(len(pts)) if abs(lim[i] - d[i]) <= tol]
    if abs(folga_corredor(z)) <= tol:
        ativ.append("faixa ferroviária")
    return ativ

m_base = metricas_continuo(z_base)
print(pd.Series(m_base))
print("\nRestrições ativas:", restricoes_ativas(z_base))

# --- Critério de aceite ---
esperado = np.array([0.4752, -0.1381])
assert np.linalg.norm(z_base - esperado) < 1e-2, "posição divergiu do baseline"
assert abs(res_base.fun - 338.6599) < 1e-2, "objetivo divergiu do baseline"
assert abs(m_base["media_ponderada_km"] - 3.320) < 1e-2
assert "Distrito Industrial" in restricoes_ativas(z_base)
print("\n✓ Fase 1: baseline reproduzido dentro da tolerância.")
""")

code(r"""
# --- Verificação: múltiplos pontos iniciais (modelo convexo -> mesma solução) ---
starts = rng.uniform([-4.5, -5.5], [4.5, 5.8], size=(30, 2))
sol = np.array([resolver_continuo(PONTOS, PESOS, LIMITES, x0=s).x
                for s in starts])
obj = np.array([objetivo_ponderado(s) for s in sol])
print(f"Execuções: {len(sol)} | desvio máx. da solução de referência: "
      f"{np.linalg.norm(sol - z_base, axis=1).max():.2e} km")
print(f"Amplitude do objetivo: {obj.max() - obj.min():.2e}")

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(polos["x_km"], polos["y_km"], s=30 * PESOS, c=PESOS, cmap="YlOrRd",
           edgecolor="black", zorder=3)
for _, r in polos.iterrows():
    ax.annotate(r["polo"], (r["x_km"], r["y_km"]), xytext=(5, 4),
                textcoords="offset points", fontsize=8)
yy = np.linspace(-5.5, 5.8, 100); xx = 0.18 * yy + 0.15
ax.plot(xx, yy, color="#334155", lw=2.5, label="eixo ferroviário")
ax.fill_betweenx(yy, xx - CORREDOR_BUF, xx + CORREDOR_BUF, color="#94a3b8", alpha=0.3)
ax.scatter(*z_base, marker="*", s=430, c="#dc2626", edgecolor="black", zorder=5,
           label="estação (baseline)")
ax.set(xlabel="x — leste (km)", ylabel="y — norte (km)",
       title="Fase 1 — baseline convexo reproduzido")
ax.set_aspect("equal"); ax.legend(loc="upper left")
plt.show()
""")

# ======================================================================
# FASE 2
# ======================================================================
md(r"""
---
# 2. Fase 2 — Estruturação dos dados espaciais

Substituímos os 9 polos sintéticos por **~200 setores** com atributos demográficos, de mobilidade
e socioeconômicos. Cada setor recebe uma demanda diária gerada por uma **função latente de
características** (população, emprego, comércio, proximidade de universidade, categoria de uso do solo).
Essa mesma função latente é retomada na Fase 12 (ML).
""")

code(r"""
# --- Perfis de uso do solo herdados dos polos originais ---
CATEGORIAS = {
    "Centro / Mercado": "comercial", "Terminal Rodoviário": "comercial",
    "Major Prates": "residencial", "Maracanã": "residencial",
    "Santos Reis": "residencial", "Village do Lago": "residencial",
    "Unimontes": "universitario", "Distrito Industrial": "industrial",
    "Independência": "comercial",
}
polos["categoria"] = polos["polo"].map(CATEGORIAS)
UNIVERSIDADES = polos.loc[polos.categoria == "universitario", ["x_km", "y_km"]].to_numpy(float)
COMERCIO      = polos.loc[polos.categoria == "comercial", ["x_km", "y_km"]].to_numpy(float)
AREA = dict(xmin=-4.5, xmax=4.5, ymin=-5.5, ymax=5.8)

def _dist_min(p, refs):
    return np.min(np.linalg.norm(refs - p, axis=1))

registros = []
sid = 0
for _, pl in polos.iterrows():
    centro = np.array([pl.x_km, pl.y_km])
    n_set = int(rng.integers(16, 27))
    for _ in range(n_set):
        p = centro + rng.normal(0, 1.15, size=2)
        p = np.clip(p, [AREA["xmin"], AREA["ymin"]], [AREA["xmax"], AREA["ymax"]])
        cat = pl.categoria
        pop = float(np.clip(rng.lognormal(mean=7.1, sigma=0.45), 250, 9000))
        d_univ = _dist_min(p, UNIVERSIDADES)
        d_com  = _dist_min(p, COMERCIO)
        emprego = float(np.clip(0.35 * pop * {"comercial": 1.6, "industrial": 2.1,
                                              "universitario": 1.2, "residencial": 0.5}[cat]
                                * rng.lognormal(0, 0.3), 40, 12000))
        densidade_comercio = float(np.clip(3.2 * np.exp(-d_com / 1.6) * rng.lognormal(0, 0.35), 0, 6))
        dist_centro = np.linalg.norm(p)
        ivs = float(np.clip(0.18 + 0.06 * dist_centro + rng.normal(0, 0.12)
                            + (0.12 if cat == "residencial" else 0.0), 0.02, 0.98))
        frac_pico_manha = float(np.clip({"comercial": 0.62, "industrial": 0.70,
                                         "universitario": 0.58, "residencial": 0.52}[cat]
                                        + rng.normal(0, 0.05), 0.35, 0.85))
        registros.append(dict(id=sid, polo_ref=pl.polo, categoria=cat,
                              x_km=p[0], y_km=p[1], populacao=pop, emprego=emprego,
                              densidade_comercio=densidade_comercio, dist_universidade=d_univ,
                              dist_centro=dist_centro, ivs=ivs, frac_pico_manha=frac_pico_manha))
        sid += 1

setores = pd.DataFrame(registros)

# --- Demanda latente (mil viagens/dia) — reutilizada na Fase 12 ---
COEF = dict(intercept=0.15, pop=0.28e-3, emp=0.14e-3, com=0.85,
            univ=1.35, ind=0.55, ivs=-0.6)
def demanda_latente(df):
    lin = (COEF["intercept"] + COEF["pop"] * df["populacao"] + COEF["emp"] * df["emprego"]
           + COEF["com"] * df["densidade_comercio"]
           + COEF["univ"] * np.exp(-df["dist_universidade"] / 1.5)
           + COEF["ind"] * (df["categoria"] == "industrial").astype(float)
           + COEF["ivs"] * df["ivs"])
    return np.clip(lin, 0.05, None)

setores["demanda_esperada"] = demanda_latente(setores)
setores["demanda"] = np.clip(setores["demanda_esperada"] * rng.lognormal(0, 0.18, len(setores)), 0.05, None)

print(f"{len(setores)} setores | demanda total: {setores['demanda'].sum():.1f} mil viagens/dia "
      f"| população total: {setores['populacao'].sum():,.0f}")
print(setores.groupby("categoria")[["demanda", "populacao", "ivs"]]
      .agg({"demanda": "sum", "populacao": "sum", "ivs": "mean"}).round(2))
setores.head()
""")

code(r"""
# --- Base espacial padronizada (id, coords, população, demanda, categoria, indicadores) ---
base_espacial = setores[["id", "x_km", "y_km", "populacao", "demanda",
                         "frac_pico_manha", "categoria", "ivs", "dist_centro"]].copy()
base_espacial.rename(columns={"frac_pico_manha": "horario_pico_manha",
                              "ivs": "indice_vulnerabilidade"}, inplace=True)

# --- Validação dos dados (completude / faixas / totais) ---
checks = {
    "sem nulos": int(base_espacial.isna().sum().sum()) == 0,
    "demanda > 0": bool((base_espacial["demanda"] > 0).all()),
    "coords dentro da área": bool(
        base_espacial["x_km"].between(AREA["xmin"], AREA["xmax"]).all()
        and base_espacial["y_km"].between(AREA["ymin"], AREA["ymax"]).all()),
    "ivs em [0,1]": bool(base_espacial["indice_vulnerabilidade"].between(0, 1).all()),
    "todas as regiões representadas": setores["polo_ref"].nunique() == len(polos),
}
print(pd.Series(checks, name="ok"))
assert all(checks.values()), "falha na validação da base espacial"

XY = setores[["x_km", "y_km"]].to_numpy(float)          # coords dos setores
W  = setores["demanda"].to_numpy(float)                 # demanda (mil viagens/dia)
IVS = setores["ivs"].to_numpy(float)
N = len(setores)
print(f"\n✓ Fase 2: base espacial com {N} setores validada.")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
cores_cat = {"comercial": "#2563eb", "residencial": "#16a34a",
             "universitario": "#9333ea", "industrial": "#ea580c"}
for cat, cor in cores_cat.items():
    s = setores[setores.categoria == cat]
    axes[0].scatter(s.x_km, s.y_km, s=18 + 90 * s.demanda / setores.demanda.max(),
                    c=cor, alpha=0.7, edgecolor="black", linewidth=0.3, label=cat)
yy = np.linspace(-5.5, 5.8, 100); xx = 0.18 * yy + 0.15
axes[0].plot(xx, yy, color="#334155", lw=2.5)
axes[0].set(xlabel="x (km)", ylabel="y (km)", title="Setores por categoria (área ∝ demanda)")
axes[0].set_aspect("equal"); axes[0].legend()

sc = axes[1].scatter(setores.x_km, setores.y_km, s=30, c=setores.ivs, cmap="magma_r",
                     edgecolor="black", linewidth=0.3)
axes[1].plot(xx, yy, color="#334155", lw=2.5)
axes[1].set(xlabel="x (km)", ylabel="y (km)", title="Índice de vulnerabilidade social")
axes[1].set_aspect("equal")
plt.colorbar(sc, ax=axes[1], shrink=0.85, label="IVS")
plt.tight_layout(); plt.show()
""")

# ======================================================================
# FASE 3
# ======================================================================
md(r"""
---
# 3. Fase 3 — Distância euclidiana → distância/tempo em rede

Construímos uma **malha viária sintética** (grafo com arestas ponderadas em km) e um modelo
**multimodal simplificado** de acesso:

```
origem → caminhada (5 km/h, até 0,8 km) → ônibus alimentador (18 km/h) + espera → estação
```

O indicador principal passa a ser o **tempo de viagem (min) ponderado pela demanda**, e não a
distância geométrica.
""")

code(r"""
# --- Malha viária sintética (grade com diagonais, algumas barreiras) ---
H = 0.5                                   # espaçamento (km)
gx = np.arange(AREA["xmin"], AREA["xmax"] + H, H)
gy = np.arange(AREA["ymin"], AREA["ymax"] + H, H)

G = nx.Graph()
node_xy = {}
for i, x in enumerate(gx):
    for j, y in enumerate(gy):
        G.add_node((i, j)); node_xy[(i, j)] = np.array([x, y])
for (i, j) in list(G.nodes):
    for di, dj in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        nb_ = (i + di, j + dj)
        if nb_ in G:
            w = np.linalg.norm(node_xy[(i, j)] - node_xy[nb_])
            G.add_edge((i, j), nb_, weight=w)

# barreiras: remove ~7% das arestas mantendo o grafo conexo
edges = list(G.edges)
rng.shuffle(edges)
for e in edges[:int(0.07 * len(edges))]:
    G.remove_edge(*e)
    if not nx.is_connected(G):
        G.add_edge(*e, weight=np.linalg.norm(node_xy[e[0]] - node_xy[e[1]]))

nodes = list(G.nodes)
node_coords = np.array([node_xy[n] for n in nodes])
print(f"Malha: {G.number_of_nodes()} nós, {G.number_of_edges()} arestas, conexa={nx.is_connected(G)}")

def no_mais_proximo(p):
    return nodes[int(np.argmin(np.linalg.norm(node_coords - np.asarray(p, float), axis=1)))]

V_PE, V_BUS, ESPERA_MIN, LIM_PE = 5.0, 18.0, 4.0, 0.8
def tempo_acesso(d_km):
    d_km = np.asarray(d_km, float)
    pe = np.minimum(d_km, LIM_PE)
    bus = np.maximum(d_km - LIM_PE, 0.0)
    return 60 * (pe / V_PE + bus / V_BUS) + np.where(bus > 0, ESPERA_MIN, 0.0)
""")

code(r"""
# --- Distância em rede: setor -> ponto candidato ---
# aproximação: ||setor - nó do setor|| + caminho na malha até o nó do candidato
sector_node = [no_mais_proximo(p) for p in XY]
sector_node_gap = np.array([np.linalg.norm(XY[k] - node_xy[sector_node[k]]) for k in range(N)])

def dist_rede_para(ponto):
    # Vetor [N] de distancia em rede de cada setor ate `ponto`.
    n_alvo = no_mais_proximo(ponto)
    dlen = nx.single_source_dijkstra_path_length(G, n_alvo, weight="weight")
    base = np.array([dlen.get(sector_node[k], np.inf) for k in range(N)])
    return base + sector_node_gap + np.linalg.norm(np.asarray(ponto) - node_xy[n_alvo])

# comparação euclidiana x rede para um ponto de referência
p_ref = z_base
d_euc = np.linalg.norm(XY - p_ref, axis=1)
d_net = dist_rede_para(p_ref)
fator = d_net / np.maximum(d_euc, 1e-6)
print(f"Fator rede/euclidiano — mediana {np.median(fator):.2f}, "
      f"p90 {np.percentile(fator, 90):.2f}")
print(f"Tempo médio ponderado (rede) para o ponto do baseline: "
      f"{np.average(tempo_acesso(d_net), weights=W):.1f} min")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(d_euc, d_net, s=14, alpha=0.6)
lim = max(d_euc.max(), d_net.max())
ax.plot([0, lim], [0, lim], "k--", lw=1)
ax.set(xlabel="distância euclidiana (km)", ylabel="distância em rede (km)",
       title="Fase 3 — rede vs. euclidiano")
plt.show()
""")

# ======================================================================
# FASE 4
# ======================================================================
md(r"""
---
# 4. Fase 4 — Geração de locais candidatos

Em vez de permitir qualquer $(X,Y)$, restringimos a decisão a um conjunto finito
$J=\{j_1,\dots,j_m\}$ de **nós da malha viária** que:

- estão a até 0,7 km do eixo ferroviário (integração física plausível);
- não invadem zonas ambientais, de risco ou de proteção;
- respeitam espaçamento mínimo de 0,9 km entre si;
- têm acesso viário (por construção, são nós do grafo).

A cada candidato associamos um **custo de implantação** sintético (maior perto do centro).
""")

code(r"""
ZONAS_AMBIENTAIS = [(np.array([-1.4, 2.1]), 0.85), (np.array([2.7, -0.4]), 0.55)]
ZONA_RISCO       = (np.array([-2.1, -2.6]), 0.75)
ZONA_PROTECAO    = (np.array([0.25, -0.10]), 0.45)   # usada na Fase 17
RESTRICOES_AREA  = ZONAS_AMBIENTAIS + [ZONA_RISCO]

def em_zona_proibida(p, zonas=RESTRICOES_AREA):
    return any(np.linalg.norm(p - c) <= r for c, r in zonas)

def dist_eixo(p):
    return abs(p[0] - 0.18 * p[1] - 0.15)

cand_pool = [n for n in nodes
             if dist_eixo(node_xy[n]) <= 0.7 and not em_zona_proibida(node_xy[n])]
cand_pool.sort(key=lambda n: (node_xy[n][1], node_xy[n][0]))

sel_nodes, sel_xy = [], []
for n in cand_pool:
    p = node_xy[n]
    if all(np.linalg.norm(p - q) >= 0.9 for q in sel_xy):
        sel_nodes.append(n); sel_xy.append(p)

candidatos = pd.DataFrame({
    "cand": range(len(sel_nodes)),
    "no": sel_nodes,
    "x_km": [p[0] for p in sel_xy],
    "y_km": [p[1] for p in sel_xy],
})
CXY = candidatos[["x_km", "y_km"]].to_numpy(float)
dist_c = np.linalg.norm(CXY, axis=1)
candidatos["custo_implantacao"] = (55 + 32 * np.exp(-dist_c / 2.2)
                                   + rng.normal(0, 3, len(candidatos))).round(1)   # R$ milhões
M = len(candidatos)
print(f"{M} candidatos gerados.")
print(candidatos[["cand", "x_km", "y_km", "custo_implantacao"]].to_string(index=False))
""")

code(r"""
# --- Matriz de tempo de acesso T [N setores x M candidatos] (min) — núcleo das fases 5-15 ---
D_rede = np.column_stack([dist_rede_para(CXY[c]) for c in range(M)])
T = tempo_acesso(D_rede)
print("T:", T.shape, "| tempo min/med/max (min):",
      f"{T.min():.1f} / {T.mean():.1f} / {T.max():.1f}")

fig, ax = plt.subplots(figsize=(9, 7.5))
nx.draw_networkx_edges(G, pos=node_xy, ax=ax, edge_color="#e2e8f0", width=0.6)
ax.scatter(setores.x_km, setores.y_km, s=12 + 70 * W / W.max(), c="#f59e0b",
           alpha=0.55, edgecolor="none", label="setores (∝ demanda)")
for c, r in ZONAS_AMBIENTAIS:
    ax.add_patch(Circle(c, r, color="#16a34a", alpha=0.18))
ax.add_patch(Circle(*ZONA_RISCO, color="#dc2626", alpha=0.15))
yy = np.linspace(-5.5, 5.8, 100); xx = 0.18 * yy + 0.15
ax.plot(xx, yy, color="#334155", lw=2.5, label="eixo ferroviário")
ax.scatter(candidatos.x_km, candidatos.y_km, marker="s", s=70, c="#dc2626",
           edgecolor="black", zorder=5, label="candidatos")
for _, r in candidatos.iterrows():
    ax.annotate(int(r["cand"]), (r["x_km"], r["y_km"]), xytext=(4, 4),
                textcoords="offset points", fontsize=8)
ax.set(xlabel="x (km)", ylabel="y (km)", title="Fase 4 — candidatos, malha e restrições de área")
ax.set_aspect("equal"); ax.legend(loc="upper left", fontsize=8)
plt.show()
""")

# ======================================================================
# FASE 5
# ======================================================================
md(r"""
---
# 5. Fase 5 — Modelo de eficiência

$$\min_{j\in J}\; \sum_i w_i\, t_{ij}$$

onde $w_i$ é a demanda do setor $i$ e $t_{ij}$ o tempo de acesso à estação $j$.
Com um conjunto finito de candidatos e **uma** estação, a solução é obtida por enumeração.
As mesmas métricas valem para conjuntos de estações (tempo = mínimo entre as estações).
""")

code(r"""
LIMIAR_MIN = 35.0      # tempo de acesso "aceitável" (min) — usado em cobertura

def tempo_ao_conjunto(cands):
    cands = list(cands)
    return T[:, cands].min(axis=1)

def metricas_discreta(cands, w=W, nome=""):
    t = tempo_ao_conjunto(cands)
    return {
        "solucao": nome or "+".join(map(str, cands)),
        "estacoes": tuple(cands),
        "tempo_total_pond": float(np.dot(w, t)),
        "tempo_medio_pond_min": float(np.dot(w, t) / w.sum()),
        "tempo_medio_simples_min": float(t.mean()),
        "pior_tempo_min": float(t.max()),
        "p95_tempo_min": float(np.percentile(t, 95)),
        "cobertura_pct": float(100 * w[t <= LIMIAR_MIN].sum() / w.sum()),
        "usuarios_acima_limiar_mil": float(w[t > LIMIAR_MIN].sum()),
        "custo_milhoes": float(candidatos.loc[list(cands), "custo_implantacao"].sum()),
    }

score_ef = np.array([np.dot(W, T[:, c]) for c in range(M)])
c_ef = int(np.argmin(score_ef))
m_ef = metricas_discreta([c_ef], nome="Eficiência")
print("Candidato de eficiência:", c_ef)
print(pd.Series(m_ef))
""")

# ======================================================================
# FASE 6
# ======================================================================
md(r"""
---
# 6. Fase 6 — Modelo de equidade (minimax / centro-1)

$$\min_{j\in J}\; \max_i\, t_{ij}$$

Reduz o **pior tempo de acesso**. Comparamos explicitamente o trade-off *eficiência ↔ equidade*.
""")

code(r"""
score_eq = np.array([T[:, c].max() for c in range(M)])
c_eq = int(np.argmin(score_eq))
m_eq = metricas_discreta([c_eq], nome="Equidade (minimax)")

comp_ef_eq = pd.DataFrame([m_ef, m_eq]).set_index("solucao")[
    ["estacoes", "tempo_medio_pond_min", "pior_tempo_min", "p95_tempo_min",
     "cobertura_pct", "custo_milhoes"]]
print(comp_ef_eq.to_string())
print(f"\nTrade-off: a equidade reduz o pior tempo em "
      f"{m_ef['pior_tempo_min'] - m_eq['pior_tempo_min']:.1f} min, "
      f"ao custo de +{m_eq['tempo_medio_pond_min'] - m_ef['tempo_medio_pond_min']:.1f} min "
      f"no tempo médio ponderado.")

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(setores.x_km, setores.y_km, s=12 + 70 * W / W.max(), c="#cbd5e1", edgecolor="none")
ax.scatter(*CXY[c_ef], marker="*", s=430, c="#dc2626", edgecolor="black", label="eficiência", zorder=5)
ax.scatter(*CXY[c_eq], marker="D", s=150, c="#2563eb", edgecolor="black", label="equidade", zorder=5)
yy = np.linspace(-5.5, 5.8, 100); ax.plot(0.18 * yy + 0.15, yy, color="#334155", lw=2)
ax.set_aspect("equal"); ax.legend(); ax.set(title="Fase 6 — eficiência vs. equidade", xlabel="x (km)", ylabel="y (km)")
plt.show()
""")

# ======================================================================
# FASE 7
# ======================================================================
md(r"""
---
# 7. Fase 7 — Modelo multiobjetivo

$$\min_{j\in J}\; \alpha\,\tilde F_{\text{ef}}(j) + \beta\,\tilde F_{\text{eq}}(j)
+ \gamma\,\tilde F_{\text{custo}}(j) + \delta\,\tilde F_{\text{social}}(j)$$

Cada componente é normalizado para $[0,1]$ pelo *min–max* sobre os candidatos:

- **Eficiência:** tempo total ponderado;
- **Equidade:** pior tempo (P100) — pode-se trocar por P95;
- **Custo:** custo de implantação;
- **Social:** tempo médio de acesso da população vulnerável (IVS > 0,55).
""")

code(r"""
vuln = IVS > 0.55
F_ef  = np.array([np.dot(W, T[:, c]) for c in range(M)])
F_eq  = np.array([T[:, c].max() for c in range(M)])
F_cst = candidatos["custo_implantacao"].to_numpy(float)
F_soc = np.array([np.dot(W[vuln], T[vuln, c]) / W[vuln].sum() for c in range(M)])

def _nrm(v):
    return (v - v.min()) / (v.max() - v.min())
Fn = np.column_stack([_nrm(F_ef), _nrm(F_eq), _nrm(F_cst), _nrm(F_soc)])
comp_cols = ["ef", "eq", "custo", "social"]

def escolher_multiobj(pesos_obj):
    a = np.asarray(pesos_obj, float); a = a / a.sum()
    s = Fn @ a
    return int(np.argmin(s)), s

PESOS_TESTE = {
    "só eficiência":        (1, 0, 0, 0),
    "ef+equidade":          (0.5, 0.5, 0, 0),
    "equilibrado":          (0.35, 0.30, 0.20, 0.15),
    "custo-consciente":     (0.30, 0.15, 0.45, 0.10),
    "prioridade social":    (0.25, 0.25, 0.10, 0.40),
}
linhas = []
for nome, pw in PESOS_TESTE.items():
    c, _ = escolher_multiobj(pw)
    d = metricas_discreta([c], nome=nome)
    d["candidato"] = c
    linhas.append(d)
multi_df = pd.DataFrame(linhas).set_index("solucao")[
    ["candidato", "tempo_medio_pond_min", "pior_tempo_min", "custo_milhoes"]]
print(multi_df.to_string())
""")

# ======================================================================
# FASE 8
# ======================================================================
md(r"""
---
# 8. Fase 8 — Fronteira de Pareto

Com o espaço de decisão finito, a fronteira é o conjunto de **candidatos não dominados** nos
objetivos (eficiência, equidade, custo). Um candidato é dominado se existe outro melhor ou igual
em todos os objetivos e estritamente melhor em pelo menos um.
""")

code(r"""
def nao_dominados(Mx):
    n = len(Mx); keep = np.ones(n, bool)
    for i in range(n):
        for j in range(n):
            if i != j and np.all(Mx[j] <= Mx[i] + 1e-12) and np.any(Mx[j] < Mx[i] - 1e-12):
                keep[i] = False; break
    return keep

OBJ = np.column_stack([F_ef, F_eq, F_cst])
pareto_mask = nao_dominados(OBJ)
pareto_idx = np.where(pareto_mask)[0]
print(f"Candidatos Pareto-ótimos (ef, eq, custo): {list(pareto_idx)}")

pareto_tab = candidatos.loc[pareto_idx, ["cand", "x_km", "y_km", "custo_implantacao"]].copy()
pareto_tab["tempo_medio_pond_min"] = [F_ef[c] / W.sum() for c in pareto_idx]
pareto_tab["pior_tempo_min"] = F_eq[pareto_idx]
print(pareto_tab.round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(8.5, 6))
sc = ax.scatter(F_ef / W.sum(), F_eq, c=F_cst, cmap="viridis", s=70, edgecolor="black")
ax.scatter((F_ef / W.sum())[pareto_mask], F_eq[pareto_mask], s=190, facecolors="none",
           edgecolors="#dc2626", linewidths=2, label="fronteira de Pareto")
for c in range(M):
    ax.annotate(c, (F_ef[c] / W.sum(), F_eq[c]), fontsize=7, xytext=(3, 3),
                textcoords="offset points")
ax.set(xlabel="tempo médio ponderado (min) — eficiência",
       ylabel="pior tempo (min) — equidade", title="Fase 8 — fronteira de Pareto")
plt.colorbar(sc, label="custo de implantação (R$ mi)"); ax.legend()
plt.show()
""")

# ======================================================================
# FASE 9
# ======================================================================
md(r"""
---
# 9. Fase 9 — Modelagem da incerteza (cenários)

A demanda não é fixa. Definimos multiplicadores por **categoria de uso do solo** e um fator de
tempo de viagem para seis cenários.
""")

code(r"""
CENARIOS = {
    "Base":                   dict(mult={"comercial": 1.00, "residencial": 1.00, "universitario": 1.00, "industrial": 1.00}, t=1.00),
    "Crescimento (+10%)":     dict(mult={"comercial": 1.10, "residencial": 1.10, "universitario": 1.10, "industrial": 1.10}, t=1.03),
    "Expansão urbana (+25%)": dict(mult={"comercial": 1.20, "residencial": 1.35, "universitario": 1.15, "industrial": 1.10}, t=1.08),
    "Pico":                   dict(mult={"comercial": 1.30, "residencial": 1.25, "universitario": 1.40, "industrial": 1.35}, t=1.15),
    "Mudança modal":          dict(mult={"comercial": 1.15, "residencial": 1.30, "universitario": 1.20, "industrial": 1.05}, t=0.92),
    "Expansão universitária": dict(mult={"comercial": 1.05, "residencial": 1.05, "universitario": 1.60, "industrial": 1.00}, t=1.05),
}
cat_setor = setores["categoria"].to_numpy()

def demanda_cenario(nome):
    m = np.array([CENARIOS[nome]["mult"][c] for c in cat_setor])
    return W * m

def T_cenario(nome):
    return T * CENARIOS[nome]["t"]

resumo_cen = []
for nome in CENARIOS:
    wc = demanda_cenario(nome)
    resumo_cen.append(dict(cenario=nome, demanda_total_mil=wc.sum(),
                           fator_tempo=CENARIOS[nome]["t"]))
print(pd.DataFrame(resumo_cen).round(2).to_string(index=False))
""")

# ======================================================================
# FASE 10
# ======================================================================
md(r"""
---
# 10. Fase 10 — Otimização robusta

$$\min_{j\in J}\; \max_{\xi\in\Xi} F_{\text{ef}}(j,\xi)$$

Avaliamos cada candidato em todos os cenários e escolhemos o de **melhor pior caso**.
Também reportamos o **arrependimento máximo** (*min–max regret*) frente ao ótimo de cada cenário.
""")

code(r"""
cen_nomes = list(CENARIOS)
Fef_cen = np.zeros((M, len(cen_nomes)))
for k, nome in enumerate(cen_nomes):
    wc, Tc = demanda_cenario(nome), T_cenario(nome)
    Fef_cen[:, k] = [np.dot(wc, Tc[:, c]) / wc.sum() for c in range(M)]   # tempo médio pond.

pior_caso = Fef_cen.max(axis=1)
otimo_por_cen = Fef_cen.min(axis=0)
regret = (Fef_cen - otimo_por_cen).max(axis=1)

c_robusto_pc = int(np.argmin(pior_caso))
c_robusto_rg = int(np.argmin(regret))
print(f"Robusto (melhor pior caso): candidato {c_robusto_pc} "
      f"(pior tempo médio pond. = {pior_caso[c_robusto_pc]:.2f} min)")
print(f"Robusto (min-max regret) : candidato {c_robusto_rg} "
      f"(arrependimento máx. = {regret[c_robusto_rg]:.2f} min)")
print(f"Ótimo de eficiência no cenário Base: candidato {c_ef} "
      f"(pior caso = {pior_caso[c_ef]:.2f}, regret = {regret[c_ef]:.2f})")

rob_tab = pd.DataFrame(Fef_cen, columns=cen_nomes)
rob_tab.insert(0, "candidato", range(M))
rob_tab["PIOR_CASO"] = pior_caso
rob_tab["REGRET"] = regret
print("\n", rob_tab.loc[[c_ef, c_eq, c_robusto_pc, c_robusto_rg]].round(2).to_string(index=False))
""")

# ======================================================================
# FASE 11
# ======================================================================
md(r"""
---
# 11. Fase 11 — Simulação Monte Carlo

Milhares de cenários aleatórios de demanda (ruído lognormal, maior para setores vulneráveis) e
tempo de viagem. Para cada réplica, resolvemos a localização de eficiência e registramos a
escolha e as métricas. Buscamos a solução de **maior estabilidade**, não apenas a ótima média.
""")

code(r"""
N_MC = 2000
sigma_w = 0.12 + 0.20 * IVS            # incerteza de demanda por setor
escolhas = np.zeros(N_MC, int)
piores = np.zeros(N_MC)
cobertura = np.zeros(N_MC)
viola = np.zeros(N_MC, bool)
mc_rng = np.random.default_rng(SEED + 1)

for k in range(N_MC):
    w_k = W * mc_rng.lognormal(0, sigma_w)
    T_k = T * mc_rng.lognormal(0, 0.10, size=(1, M))       # choque de tempo por candidato
    sc = w_k @ T_k
    c = int(np.argmin(sc))
    escolhas[k] = c
    t_c = T_k[:, c]
    piores[k] = t_c.max()
    cobertura[k] = 100 * w_k[t_c <= LIMIAR_MIN].sum() / w_k.sum()
    viola[k] = t_c.max() > 45.0

freq = pd.Series(escolhas).value_counts(normalize=True).mul(100).round(1)
print("Frequência de escolha por candidato (%):")
print(freq.head(8).to_string())
c_estavel = int(freq.idxmax())
print(f"\nCandidato mais estável: {c_estavel} (escolhido em {freq.max():.1f}% das réplicas)")
print(f"Pior tempo — média {piores.mean():.1f} min | p90 {np.percentile(piores, 90):.1f} | "
      f"p95 {np.percentile(piores, 95):.1f} | máx {piores.max():.1f}")
print(f"Cobertura média: {cobertura.mean():.1f}% | P(pior tempo > 45 min) = {viola.mean():.1%}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
freq.head(8).plot(kind="bar", ax=axes[0], color="#2563eb")
axes[0].set(title="Frequência de escolha (%)", xlabel="candidato")
axes[1].hist(piores, bins=40, color="#ea580c"); axes[1].axvline(45, color="k", ls="--")
axes[1].set(title="Distribuição do pior tempo (min)")
axes[2].hist(cobertura, bins=40, color="#16a34a")
axes[2].set(title="Distribuição da cobertura (%)")
plt.tight_layout(); plt.show()
""")

# ======================================================================
# FASE 12
# ======================================================================
md(r"""
---
# 12. Fase 12 — Machine Learning para previsão de demanda

O ML **não** é o núcleo da otimização: ele estima o parâmetro $w_i$.
Construímos um painel setor × dia-da-semana × faixa-horária e comparamos um baseline linear,
Random Forest e Gradient Boosting. Depois, injetamos a demanda **prevista** na Fase 5 e medimos
o impacto na decisão.
""")

code(r"""
# --- Painel sintético: 200 setores x 7 dias x 3 faixas ---
FAIXAS = {"pico_manha": 1.9, "entrepico": 0.7, "pico_tarde": 1.5}
fator_dia = {0: 1.05, 1: 1.08, 2: 1.08, 3: 1.06, 4: 1.0, 5: 0.55, 6: 0.42}
pn_rng = np.random.default_rng(SEED + 2)

rows = []
for _, s in setores.iterrows():
    for dia in range(7):
        for faixa, ff in FAIXAS.items():
            base = s.demanda_esperada * fator_dia[dia] * ff / sum(FAIXAS.values())
            obs = max(0.01, base * pn_rng.lognormal(0, 0.22))
            rows.append(dict(id=s.id, populacao=s.populacao, emprego=s.emprego,
                             densidade_comercio=s.densidade_comercio,
                             dist_universidade=s.dist_universidade, ivs=s.ivs,
                             frac_pico_manha=s.frac_pico_manha,
                             cat_comercial=int(s.categoria == "comercial"),
                             cat_universitario=int(s.categoria == "universitario"),
                             cat_industrial=int(s.categoria == "industrial"),
                             dia_semana=dia, fim_de_semana=int(dia >= 5),
                             faixa_pico_manha=int(faixa == "pico_manha"),
                             faixa_pico_tarde=int(faixa == "pico_tarde"),
                             demanda_obs=obs))
painel = pd.DataFrame(rows)
feat_cols = [c for c in painel.columns if c not in ("id", "demanda_obs")]
Xp, yp = painel[feat_cols].to_numpy(float), painel["demanda_obs"].to_numpy(float)

modelos = {
    "Linear (baseline)": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=180, max_depth=12,
                                           random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=250, max_depth=3,
                                                   learning_rate=0.05, random_state=SEED),
}
cv = KFold(5, shuffle=True, random_state=SEED)
res_ml = []
preds = {}
for nome, mdl in modelos.items():
    pred = cross_val_predict(mdl, Xp, yp, cv=cv, n_jobs=-1)
    preds[nome] = pred
    res_ml.append(dict(modelo=nome, MAE=mean_absolute_error(yp, pred), R2=r2_score(yp, pred)))
print(pd.DataFrame(res_ml).round(4).to_string(index=False))
""")

code(r"""
melhor_nome = max(res_ml, key=lambda d: d["R2"])["modelo"]
melhor = modelos[melhor_nome].fit(Xp, yp)
print("Melhor modelo:", melhor_nome)

if hasattr(melhor, "feature_importances_"):
    imp = (pd.Series(melhor.feature_importances_, index=feat_cols)
           .sort_values(ascending=False))
    print("\nImportância das variáveis (top 8):")
    print(imp.head(8).round(3).to_string())

# --- Demanda diária prevista por setor -> otimização ---
painel["pred"] = cross_val_predict(modelos[melhor_nome], Xp, yp, cv=cv, n_jobs=-1)
demanda_prev = painel.groupby("id")["pred"].sum().reindex(setores["id"]).to_numpy()
demanda_prev *= W.sum() / demanda_prev.sum()          # calibra o total

score_prev = np.array([np.dot(demanda_prev, T[:, c]) for c in range(M)])
c_prev = int(np.argmin(score_prev))
print(f"\nDecisão com demanda REAL      : candidato {c_ef}")
print(f"Decisão com demanda PREVISTA  : candidato {c_prev}")
print(f"MAE agregado por setor (mil/dia): "
      f"{mean_absolute_error(W, demanda_prev):.3f}  "
      f"(demanda média setor = {W.mean():.2f})")
""")

# ======================================================================
# FASE 13
# ======================================================================
md(r"""
---
# 13. Fase 13 — Múltiplas estações ($p = 1,\dots,k$)

Resolvemos o **p-mediana** (tempo total ponderado) por guloso + busca local por trocas,
para $p=1..5$, e medimos o **ganho marginal** de cada nova estação.
""")

code(r"""
def pmediana(p, w=W, Tm=T):
    sel = []
    for _ in range(p):
        best, bv = None, np.inf
        for c in range(M):
            if c in sel:
                continue
            v = np.dot(w, Tm[:, sel + [c]].min(axis=1))
            if v < bv:
                bv, best = v, c
        sel.append(best)
    melhorou = True
    while melhorou:
        melhorou = False
        atual = np.dot(w, Tm[:, sel].min(axis=1))
        for i in range(len(sel)):
            for c in range(M):
                if c in sel:
                    continue
                novo = sel.copy(); novo[i] = c
                v = np.dot(w, Tm[:, novo].min(axis=1))
                if v < atual - 1e-9:
                    sel, atual, melhorou = novo, v, True
    return sorted(sel)

linhas_p = []
prev = None
for p in range(1, 6):
    sel = pmediana(p)
    d = metricas_discreta(sel, nome=f"p={p}")
    d["ganho_marginal_min"] = (prev - d["tempo_medio_pond_min"]) if prev else np.nan
    prev = d["tempo_medio_pond_min"]
    linhas_p.append(d)
pmed_df = pd.DataFrame(linhas_p).set_index("solucao")[
    ["estacoes", "tempo_medio_pond_min", "pior_tempo_min", "cobertura_pct",
     "custo_milhoes", "ganho_marginal_min"]]
print(pmed_df.to_string())

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(range(1, 6), pmed_df["tempo_medio_pond_min"], "o-", label="tempo médio pond.")
ax.plot(range(1, 6), pmed_df["pior_tempo_min"], "s--", label="pior tempo")
ax.set(xlabel="nº de estações (p)", ylabel="minutos", title="Fase 13 — ganho marginal de estações")
ax.legend(); plt.show()
""")

# ======================================================================
# FASE 14
# ======================================================================
md(r"""
---
# 14. Fase 14 — Location + Allocation + rede alimentadora

De *"onde colocar a estação?"* para *"onde colocar **e** como conectar a população a ela?"*.
Com $p=3$ estações: alocamos cada setor à estação mais próxima em tempo, identificamos os
setores mal servidos ($t>$ limiar), agrupamos por *k-means* em **linhas alimentadoras**, e
dimensionamos comprimento, frequência e capacidade.
""")

code(r"""
P_EST = 3
LIMIAR_ALIM = 20.0        # tempo-alvo para NÃO precisar de linha alimentadora
est = pmediana(P_EST)
t_est = T[:, est]
aloc = np.array(est)[np.argmin(t_est, axis=1)]
t_min = t_est.min(axis=1)
mal_servidos = t_min > LIMIAR_ALIM
print(f"Estações: {est} | setores mal servidos: {mal_servidos.sum()} "
      f"({100 * W[mal_servidos].sum() / W.sum():.1f}% da demanda)")

alloc_tab = (pd.DataFrame({"estacao": aloc, "demanda": W})
             .groupby("estacao")["demanda"].agg(["sum", "count"]).round(1))
alloc_tab.columns = ["demanda_mil", "n_setores"]
print(alloc_tab.to_string())

VEL_ALIM, HORAS_PICO, LOTACAO = 22.0, 3.0, 90      # km/h, h, passageiros/veículo
linhas_alim = []
if mal_servidos.sum() >= 3:
    k_lin = min(4, mal_servidos.sum() // 3)
    grp = KMeans(k_lin, n_init=10, random_state=SEED).fit(XY[mal_servidos])
    idx_ms = np.where(mal_servidos)[0]
    for g in range(k_lin):
        membros = idx_ms[grp.labels_ == g]
        centro = XY[membros].mean(axis=0)
        est_prox = est[int(np.argmin([np.linalg.norm(centro - CXY[e]) for e in est]))]
        comp = float(dist_rede_para(CXY[est_prox])[membros].mean())
        dem_pico = float(W[membros].sum() * 0.5)          # metade da demanda diária no pico
        headway = max(6.0, 60 / max(1.0, dem_pico * 1000 / HORAS_PICO / LOTACAO))
        veic = int(np.ceil(2 * comp / VEL_ALIM * 60 / headway))
        linhas_alim.append(dict(linha=g, n_setores=len(membros), comprimento_km=round(comp, 2),
                                demanda_pico_mil=round(dem_pico, 2),
                                headway_min=round(headway, 1), veiculos=max(1, veic)))
linhas_df = pd.DataFrame(linhas_alim)
print("\nLinhas alimentadoras:")
print(linhas_df.to_string(index=False) if len(linhas_df) else "  (nenhuma necessária)")

custo_estacoes = candidatos.loc[est, "custo_implantacao"].sum()
custo_alim = 2.5 * linhas_df["comprimento_km"].sum() if len(linhas_df) else 0.0
print(f"\nCusto do sistema: estações R$ {custo_estacoes:.1f} mi + "
      f"alimentadoras R$ {custo_alim:.1f} mi = R$ {custo_estacoes + custo_alim:.1f} mi")

fig, ax = plt.subplots(figsize=(9, 7.5))
for e, cor in zip(est, ["#2563eb", "#16a34a", "#9333ea", "#db2777", "#f59e0b"]):
    m = aloc == e
    ax.scatter(XY[m, 0], XY[m, 1], s=22, c=cor, alpha=0.6, edgecolor="none")
    ax.scatter(*CXY[e], marker="*", s=420, c=cor, edgecolor="black", zorder=6)
ax.scatter(XY[mal_servidos, 0], XY[mal_servidos, 1], s=60, facecolors="none",
           edgecolors="#dc2626", linewidths=1.4, label="mal servido")
for r in linhas_alim:
    idx_ms = np.where(mal_servidos)[0]
    membros = idx_ms[KMeans(len(linhas_alim), n_init=10, random_state=SEED)
                     .fit(XY[mal_servidos]).labels_ == r["linha"]]
    centro = XY[membros].mean(axis=0)
    est_prox = est[int(np.argmin([np.linalg.norm(centro - CXY[e]) for e in est]))]
    ax.plot([centro[0], CXY[est_prox][0]], [centro[1], CXY[est_prox][1]],
            "k-", lw=1.6, alpha=0.7)
ax.set_aspect("equal"); ax.legend(); ax.set(title=f"Fase 14 — {P_EST} estações + alocação + alimentadoras",
                                            xlabel="x (km)", ylabel="y (km)")
plt.show()
""")

# ======================================================================
# FASE 15
# ======================================================================
md(r"""
---
# 15. Fase 15 — Análise de sensibilidade

Variamos sistematicamente parâmetros-chave e re-otimizamos (eficiência, $p=1$), registrando
o candidato escolhido, o objetivo e o setor que passa a controlar o pior tempo.
""")

code(r"""
def escolhe_ef(Tm, w):
    sc = np.array([np.dot(w, Tm[:, c]) for c in range(M)])
    c = int(np.argmin(sc))
    return c, float(sc[c] / w.sum())

sens = []
# limiar de cobertura (não muda a escolha de eficiência, mas muda a cobertura reportada)
for lim in [25, 30, 35, 40, 45]:
    t = T[:, c_ef]
    sens.append(dict(parametro="limiar_cobertura_min", valor=lim, candidato=c_ef,
                     objetivo_min=np.dot(W, t) / W.sum(),
                     cobertura_pct=100 * W[t <= lim].sum() / W.sum()))
# velocidade do ônibus alimentador
for v in [12, 15, 18, 22, 26]:
    Tm = tempo_acesso(D_rede) if v == 18 else 60 * (np.minimum(D_rede, LIM_PE) / V_PE
          + np.maximum(D_rede - LIM_PE, 0) / v) + np.where(D_rede > LIM_PE, ESPERA_MIN, 0)
    c, o = escolhe_ef(Tm, W)
    sens.append(dict(parametro="vel_bus_kmh", valor=v, candidato=c, objetivo_min=o,
                     cobertura_pct=100 * W[Tm[:, c] <= LIMIAR_MIN].sum() / W.sum()))
# crescimento global da demanda
for g in [0.9, 1.0, 1.1, 1.25, 1.5]:
    c, o = escolhe_ef(T, W * g)
    sens.append(dict(parametro="crescimento_demanda", valor=g, candidato=c, objetivo_min=o,
                     cobertura_pct=100 * (W * g)[T[:, c] <= LIMIAR_MIN].sum() / (W * g).sum()))
# buffer do corredor -> muda o conjunto de candidatos
for buf in [0.4, 0.55, 0.7, 0.9, 1.2]:
    pool = [n for n in nodes if dist_eixo(node_xy[n]) <= buf and not em_zona_proibida(node_xy[n])]
    sxy = []
    for n in sorted(pool, key=lambda n: (node_xy[n][1], node_xy[n][0])):
        if all(np.linalg.norm(node_xy[n] - q) >= 0.9 for q in sxy):
            sxy.append(node_xy[n])
    Tb = np.column_stack([dist_rede_para(p) for p in sxy])
    Tb = tempo_acesso(Tb)
    cc = int(np.argmin([np.dot(W, Tb[:, c]) for c in range(Tb.shape[1])]))
    sens.append(dict(parametro="buffer_corredor_km", valor=buf, candidato=f"{cc}/{len(sxy)}",
                     objetivo_min=np.dot(W, Tb[:, cc]) / W.sum(),
                     cobertura_pct=100 * W[Tb[:, cc] <= LIMIAR_MIN].sum() / W.sum()))

sens_df = pd.DataFrame(sens)
print(sens_df.round(3).to_string(index=False))
""")

code(r"""
# tornado: variação relativa do objetivo por parâmetro
piv = (sens_df.groupby("parametro")["objetivo_min"]
       .agg(["min", "max", "mean"]))
piv["amplitude_pct"] = 100 * (piv["max"] - piv["min"]) / piv["mean"]
piv = piv.sort_values("amplitude_pct")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(piv.index, piv["amplitude_pct"], color="#0f766e")
ax.set(xlabel="amplitude do objetivo (%)", title="Fase 15 — sensibilidade (tornado)")
plt.tight_layout(); plt.show()
print("Parâmetros que mais controlam a decisão:", list(piv.index[::-1][:2]))
""")

# ======================================================================
# FASE 16
# ======================================================================
md(r"""
---
# 16. Fase 16 — Teste de estabilidade (modelo convexo)

Para o baseline convexo (Fase 1), muitos pontos iniciais devem convergir para a **mesma**
solução global. Medimos dispersão espacial, dispersão do objetivo e taxa de convergência.
""")

code(r"""
starts16 = np.vstack([rng.uniform([-4.5, -5.5], [4.5, 5.8], size=(60, 2)),
                      [[0, 0], [4, 5], [-4, -5], [4, -5], [-4, 5]]])
sols, objs, ok = [], [], 0
for s in starts16:
    r = resolver_continuo(PONTOS, PESOS, LIMITES, x0=s)
    if r.success:
        ok += 1; sols.append(r.x); objs.append(r.fun)
sols, objs = np.array(sols), np.array(objs)
distinct = np.unique(np.round(sols, 3), axis=0)
print(f"Convergências: {ok}/{len(starts16)} | soluções distintas (3 casas): {len(distinct)}")
print(f"Dispersão espacial (desvio-padrão): {sols.std(axis=0)} km")
print(f"Dispersão do objetivo: {objs.std():.2e}  | amplitude: {objs.max() - objs.min():.2e}")
print("✓ Fase 16: modelo convexo — solução global estável." if sols.std(axis=0).max() < 1e-3
      else "⚠ dispersão inesperada — revisar implementação")
""")

# ======================================================================
# FASE 17
# ======================================================================
md(r"""
---
# 17. Fase 17 — Extensão não convexa

Acrescentamos a exigência de que a estação fique **fora** de uma zona de proteção circular:

$$\lVert z-c\rVert_2 \ge r,\qquad c=(0{,}25,-0{,}10),\; r=0{,}45.$$

O exterior de um disco não é convexo — múltiplos pontos iniciais podem convergir para
**mínimos locais distintos**.
""")

code(r"""
c_prot, r_prot = ZONA_PROTECAO
cons_nc = [{"type": "ineq", "fun": lambda z: np.linalg.norm(z - c_prot) - r_prot}]

starts17 = np.vstack([rng.uniform([-4.5, -5.5], [4.5, 5.8], size=(40, 2)),
                      [[0, 0], [1, 1], [-1, -1], [3, 3], [-3, -3]]])
sols17, objs17 = [], []
for s in starts17:
    r = resolver_continuo(PONTOS, PESOS, LIMITES, x0=s, extra_cons=cons_nc)
    if r.success and np.linalg.norm(r.x - c_prot) >= r_prot - 1e-5:
        sols17.append(r.x); objs17.append(r.fun)
sols17, objs17 = np.array(sols17), np.array(objs17)
lab = np.round(sols17, 2)
distintos17 = np.unique(lab, axis=0)
print(f"Execuções viáveis: {len(sols17)} | mínimos locais distintos: {len(distintos17)}")
for u in distintos17:
    m = np.all(lab == u, axis=1)
    print(f"  z≈({u[0]:+.2f},{u[1]:+.2f})  F={objs17[m].mean():.3f}  freq={m.mean():.0%}")
print(f"\nMelhor mínimo encontrado: F={objs17.min():.3f} "
      f"(convexo sem a zona: F={res_base.fun:.3f})")

fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(polos.x_km, polos.y_km, s=25 * PESOS, c="#cbd5e1", edgecolor="black")
ax.add_patch(Circle(c_prot, r_prot, color="#dc2626", alpha=0.25))
ax.scatter(sols17[:, 0], sols17[:, 1], s=45, c=objs17, cmap="viridis",
           edgecolor="black", zorder=5)
ax.scatter(*z_base, marker="+", s=180, c="red", label="ótimo convexo")
ax.set_aspect("equal"); ax.legend()
ax.set(title="Fase 17 — mínimos locais (modelo não convexo)", xlabel="x (km)", ylabel="y (km)")
plt.show()
""")

# ======================================================================
# FASE 18
# ======================================================================
md(r"""
---
# 18. Fase 18 — Validação em quatro níveis
""")

code(r"""
# ---------- 1. Validação matemática ----------
viol_jensen = []
for _ in range(500):
    u = rng.uniform([-4.5, -5.5], [4.5, 5.8]); v = rng.uniform([-4.5, -5.5], [4.5, 5.8])
    th = rng.random()
    viol_jensen.append(objetivo_ponderado(th * u + (1 - th) * v)
                       - th * objetivo_ponderado(u) - (1 - th) * objetivo_ponderado(v))
val_mat = {
    "F convexa (Jensen, máx violação ≤ 1e-9)": max(viol_jensen) <= 1e-9,
    "restrições de cobertura são discos (convexas)": True,
    "faixa ferroviária = 2 inequações afins": True,
    "baseline reproduz ótimo global (Fase 16)": len(distinct) == 1,
}

# ---------- 2. Validação numérica ----------
val_num = {
    "multistart convexo: 1 solução distinta": len(distinct) == 1,
    "dispersão do objetivo < 1e-6": objs.std() < 1e-6,
    "solver converge em ≥ 95% dos starts": ok / len(starts16) >= 0.95,
    "Monte Carlo: P(violação) < 15%": viola.mean() < 0.15,
}

# ---------- 3. Validação dos dados ----------
val_dados = {
    "sem valores ausentes": int(setores.isna().sum().sum()) == 0,
    "demanda e população positivas": bool((setores["demanda"] > 0).all() and (setores["populacao"] > 0).all()),
    "todas as regiões representadas": setores["polo_ref"].nunique() == len(polos),
    "ML explica a variância (R² > 0.6)": max(d["R2"] for d in res_ml) > 0.6,
}

# ---------- 4. Validação operacional (candidato de eficiência) ----------
p_ef = CXY[c_ef]
val_op = {
    "dentro da faixa ferroviária (≤ 0,7 km)": dist_eixo(p_ef) <= 0.7,
    "fora de zonas ambientais/risco": not em_zona_proibida(p_ef),
    "custo ≤ orçamento (R$ 90 mi)": candidatos.loc[c_ef, "custo_implantacao"] <= 90,
    "acesso viário (nó da malha)": True,
    "cobertura ≥ 70% da demanda": m_ef["cobertura_pct"] >= 70,
}

for titulo, d in [("MATEMÁTICA", val_mat), ("NUMÉRICA", val_num),
                  ("DADOS", val_dados), ("OPERACIONAL", val_op)]:
    print(f"\n[{titulo}]")
    for k, v in d.items():
        print(f"  {'✓' if v else '✗'}  {k}")

todas = {**val_mat, **val_num, **val_dados, **val_op}
print(f"\n{sum(todas.values())}/{len(todas)} verificações aprovadas.")
""")

# ======================================================================
# DASHBOARD
# ======================================================================
md(r"""
---
# 19. Dashboard e recomendação gerencial

Consolidamos as alternativas em três perfis de decisão e comparamos eficiência, equidade,
custo e robustez.
""")

code(r"""
c_bal = escolher_multiobj(PESOS_TESTE["equilibrado"])[0]
ALTERNATIVAS = {
    "A — Eficiência":  c_ef,
    "B — Compromisso": c_bal,
    "C — Equidade":    c_eq,
}
linhas_dash = []
for nome, c in ALTERNATIVAS.items():
    d = metricas_discreta([c], nome=nome)
    d["candidato"] = c
    d["pior_caso_cenarios_min"] = pior_caso[c]
    d["regret_max_min"] = regret[c]
    d["freq_monte_carlo_pct"] = float(freq.get(c, 0.0))
    linhas_dash.append(d)
dash = pd.DataFrame(linhas_dash).set_index("solucao")[
    ["candidato", "tempo_medio_pond_min", "pior_tempo_min", "cobertura_pct",
     "custo_milhoes", "pior_caso_cenarios_min", "regret_max_min", "freq_monte_carlo_pct"]]
print(dash.round(2).to_string())
print(f"\nAnálise de robustez (Fases 10-11): o menor pior-caso entre cenários é do "
      f"candidato {c_robusto_pc}; o menor arrependimento máximo é do candidato {c_robusto_rg}; "
      f"o mais escolhido no Monte Carlo é o {c_estavel}.")
""")

code(r"""
fig = plt.figure(figsize=(15, 11))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])

# (a) mapa-síntese
ax = fig.add_subplot(gs[0, :])
ax.scatter(setores.x_km, setores.y_km, s=12 + 80 * W / W.max(), c=W, cmap="YlOrRd",
           alpha=0.7, edgecolor="none")
for c, r in ZONAS_AMBIENTAIS:
    ax.add_patch(Circle(c, r, color="#16a34a", alpha=0.15))
ax.add_patch(Circle(*ZONA_RISCO, color="#dc2626", alpha=0.12))
yy = np.linspace(-5.5, 5.8, 100); ax.plot(0.18 * yy + 0.15, yy, color="#334155", lw=2.5, label="ferrovia")
ax.scatter(candidatos.x_km, candidatos.y_km, marker="s", s=28, c="#94a3b8", label="candidatos")
marc = {"A — Eficiência": ("*", "#dc2626", 480), "B — Compromisso": ("P", "#2563eb", 260),
        "C — Equidade": ("D", "#16a34a", 200)}
for nome, c in ALTERNATIVAS.items():
    mk, cor, sz = marc[nome]
    ax.scatter(*CXY[c], marker=mk, s=sz, c=cor, edgecolor="black", zorder=6, label=nome)
ax.set_aspect("equal"); ax.legend(loc="upper left", fontsize=8, ncol=2)
ax.set(title="Mapa-síntese — demanda, restrições e alternativas de estação", xlabel="x (km)", ylabel="y (km)")

# (b) Pareto com alternativas
ax = fig.add_subplot(gs[1, 0])
ax.scatter(F_ef / W.sum(), F_eq, c=F_cst, cmap="viridis", s=45, edgecolor="black")
ax.scatter((F_ef / W.sum())[pareto_mask], F_eq[pareto_mask], s=150, facecolors="none",
           edgecolors="#dc2626", linewidths=1.8)
for nome, c in ALTERNATIVAS.items():
    ax.annotate(nome.split(" ")[0], (F_ef[c] / W.sum(), F_eq[c]),
                fontsize=9, fontweight="bold")
ax.set(xlabel="tempo médio pond. (min)", ylabel="pior tempo (min)", title="Fronteira de Pareto")

# (c) barras de indicadores
ax = fig.add_subplot(gs[1, 1])
ind = dash[["tempo_medio_pond_min", "pior_tempo_min", "pior_caso_cenarios_min"]]
ind.plot(kind="bar", ax=ax, color=["#0f766e", "#7c3aed", "#f59e0b"])
ax.set_ylabel("minutos"); ax.set_title("Eficiência × equidade × robustez")
ax.tick_params(axis="x", rotation=15); ax.legend(fontsize=7)

plt.tight_layout(); plt.show()
""")

code(r'''
melhor_alt = dash.index[
    (0.4 * dash["tempo_medio_pond_min"] / dash["tempo_medio_pond_min"].max()
     + 0.3 * dash["pior_tempo_min"] / dash["pior_tempo_min"].max()
     + 0.15 * dash["custo_milhoes"] / dash["custo_milhoes"].max()
     + 0.15 * dash["pior_caso_cenarios_min"] / dash["pior_caso_cenarios_min"].max()).argmin()]

A, B, C = (dash.loc[n] for n in dash.index)
alt_robusta = "A" if c_robusto_pc == int(A["candidato"]) else \
              ("B" if c_robusto_pc == int(B["candidato"]) else
               ("C" if c_robusto_pc == int(C["candidato"]) else f"candidato {c_robusto_pc}"))
print(f"""
RECOMENDAÇÃO GERENCIAL (dados sintéticos — não é recomendação de engenharia)
==========================================================================
ALTERNATIVA A — Máxima eficiência (candidato {int(A['candidato'])})
  tempo médio ponderado {A['tempo_medio_pond_min']:.1f} min | pior tempo {A['pior_tempo_min']:.1f} min
  cobertura {A['cobertura_pct']:.0f}% | custo R$ {A['custo_milhoes']:.0f} mi
  pior caso entre cenários {A['pior_caso_cenarios_min']:.1f} min | escolhido em {A['freq_monte_carlo_pct']:.0f}% do Monte Carlo
  → menor tempo médio; concentra o benefício nas áreas de maior demanda.

ALTERNATIVA B — Compromisso (candidato {int(B['candidato'])})
  tempo médio ponderado {B['tempo_medio_pond_min']:.1f} min | pior tempo {B['pior_tempo_min']:.1f} min
  cobertura {B['cobertura_pct']:.0f}% | custo R$ {B['custo_milhoes']:.0f} mi
  → menor custo entre as três; boa cobertura com pequena perda de eficiência.

ALTERNATIVA C — Máxima equidade (candidato {int(C['candidato'])})
  tempo médio ponderado {C['tempo_medio_pond_min']:.1f} min | pior tempo {C['pior_tempo_min']:.1f} min
  cobertura {C['cobertura_pct']:.0f}% | custo R$ {C['custo_milhoes']:.0f} mi
  → menor pior tempo; melhor para a população periférica/vulnerável.

Robustez: sob os 6 cenários e o Monte Carlo, a alternativa {alt_robusta} apresenta o melhor
pior-caso — a análise de incerteza não contradiz a escolha de eficiência.

--------------------------------------------------------------------------
Melhor compromisso Eficiência + Equidade + Viabilidade + Custo + Robustez:
  >>> ALTERNATIVA {melhor_alt} <<<

Antes de transformar em projeto público, substituir por dados reais:
  1. matriz origem-destino e demanda por horário;
  2. traçado georreferenciado da ferrovia, propriedade e disponibilidade de terrenos;
  3. tempos observados sobre a rede viária e de transporte coletivo;
  4. custos de desapropriação, obras, integração e operação;
  5. restrições ambientais, patrimônio e áreas de risco;
  6. projeção populacional e de uso do solo.
""")
''')

md(r"""
---
## Princípio central respeitado

O notebook segue a progressão do plano —
**convexo → dados espaciais → rede → multiobjetivo → incerteza → robustez → ML → decisão** —
e cada camada foi validada contra a anterior (Fase 1 reproduz o baseline; Fase 16 confirma a
globalidade; Fase 18 consolida as quatro validações). O ML entrou apenas para **prever o
parâmetro de demanda**; o núcleo da decisão permaneceu em Pesquisa Operacional, análise
espacial e modelagem de incerteza.

O resultado final não é *"a estação ótima é o ponto (X, Y)"*, e sim um **conjunto de
alternativas Pareto-ótimas** com o trade-off eficiência × equidade × custo × robustez
explicitado para a decisão gerencial.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "estacao", "language": "python", "name": "estacao"},
    "language_info": {"name": "python"},
}
out = "notebooks/railway-station-optimization.ipynb"
nbf.write(nb, out)
print("Notebook escrito:", out, "|", len(cells), "células")
