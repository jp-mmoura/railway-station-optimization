# Localização Otimizada de Estação Ferroviária — Montes Claros (MG)

Implementação completa do `plano_implementacao_localizacao_estacao.md`, que parte do
**baseline convexo** da atividade original e evolui, em 18 fases, para uma solução
**espacial, multiobjetivo e robusta**.

> ⚠️ **Dados sintéticos e determinísticos (`SEED = 42`).** Os nomes remetem a Montes Claros,
> mas nada aqui constitui levantamento oficial ou recomendação de engenharia de transportes.
> O objetivo é demonstrar a *arquitetura de decisão*.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `Atividade_Localizacao_Estacao_Trens_Montes_Claros.ipynb` | Atividade original (baseline convexo + desafio ao aluno) |
| `plano_implementacao_localizacao_estacao.md` | Plano de implementação (18 fases / 11 sprints) |
| `Implementacao_Plano_Localizacao_Estacao_Montes_Claros.ipynb` | **Implementação do plano, executada de ponta a ponta** |

## Progressão implementada

```
Modelo Convexo → Dados Espaciais → Rede de Transporte → Multiobjetivo
→ Incerteza → Robustez → Machine Learning → Decisão
```

| Fase | Seção | O que faz |
|---|---|---|
| 1 | §1 | Reproduz e valida o baseline convexo (Weber ponderado, SLSQP). Critério de aceite automatizado. |
| 2 | §2 | Gera ~180 setores com demografia, mobilidade e IVS; demanda vem de uma função latente de características. |
| 3 | §3 | Malha viária sintética (NetworkX) + modelo multimodal de **tempo** de acesso (caminhada + ônibus + espera). |
| 4 | §4 | Conjunto finito de candidatos sobre nós da malha, filtrados por corredor, zonas ambientais/risco e espaçamento. |
| 5 | §5 | Modelo de eficiência: `min Σ wᵢ·tᵢⱼ`. |
| 6 | §6 | Modelo de equidade: `min maxᵢ tᵢⱼ` (minimax / centro-1). |
| 7 | §7 | Multiobjetivo escalarizado: eficiência + equidade + custo + social (normalizados). |
| 8 | §8 | Fronteira de Pareto sobre (eficiência, equidade, custo) — candidatos não dominados. |
| 9 | §9 | Seis cenários de incerteza (multiplicadores de demanda por categoria + fator de tempo). |
| 10 | §10 | Otimização robusta: melhor pior-caso e *min–max regret* entre cenários. |
| 11 | §11 | Monte Carlo (2000 réplicas): distribuição das métricas e **frequência de escolha** de cada candidato. |
| 12 | §12 | ML para prever demanda (Linear / Random Forest / Gradient Boosting); demanda prevista → otimização. |
| 13 | §13 | Múltiplas estações: p-mediana (guloso + busca local) para p = 1..5 e ganho marginal. |
| 14 | §14 | Location + Allocation + rede alimentadora (alocação, clustering, headway, frota, custo do sistema). |
| 15 | §15 | Análise de sensibilidade (limiar, velocidade, crescimento, buffer) + tornado. |
| 16 | §16 | Teste de estabilidade do modelo convexo (65 pontos iniciais → mesma solução global). |
| 17 | §17 | Extensão não convexa (exterior de disco) → múltiplos mínimos locais. |
| 18 | §18 | Validação em quatro níveis: matemática, numérica, dados, operacional. |
| — | §19 | Dashboard + recomendação gerencial com alternativas A / B / C. |

## Como executar

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m ipykernel install --user --name estacao
jupyter notebook Implementacao_Plano_Localizacao_Estacao_Montes_Claros.ipynb
```

Ou execução headless:

```bash
python3 -m nbconvert --to notebook --execute --inplace \
  Implementacao_Plano_Localizacao_Estacao_Montes_Claros.ipynb
```

Tempo de execução: ~1 min.

## Resultado

O produto final **não** é *"a estação ótima é o ponto (X, Y)"*, e sim um conjunto de
alternativas Pareto-ótimas com o trade-off **eficiência × equidade × custo × robustez**
explicitado para a decisão. O ML é usado apenas para **estimar o parâmetro de demanda**;
o núcleo da decisão permanece em Pesquisa Operacional, análise espacial e modelagem de incerteza.
