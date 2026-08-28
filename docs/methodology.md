# Plano de Implementação — Localização Otimizada de Estação Ferroviária

## 1. Objetivo do projeto

Desenvolver uma solução de Ciência de Dados + Pesquisa Operacional para determinar a localização de uma ou mais estações ferroviárias urbanas, buscando equilibrar:

- **Eficiência:** minimizar o custo/tempo total de acesso da demanda;
- **Equidade:** evitar que regiões específicas fiquem excessivamente distantes;
- **Viabilidade:** respeitar infraestrutura, território, orçamento e demais restrições;
- **Robustez:** garantir que a decisão continue adequada diante de incertezas nos dados e nas premissas.

O modelo do notebook será mantido como **baseline científico**, evoluindo progressivamente para uma solução espacial, multiobjetivo e robusta.

---

# 2. Arquitetura geral

```text
                         DADOS
                           │
             ┌─────────────┴─────────────┐
             │                           │
          DEMANDA                    GEOGRAFIA
             │                           │
             ▼                           ▼
     Previsão de demanda            Rede viária
             │                      Ferrovia
             │                      Terrenos
             │                      Restrições
             └─────────────┬─────────────┘
                           │
                           ▼
                 GERAÇÃO DE CENÁRIOS
                           │
                           ▼
                  MODELO DE OTIMIZAÇÃO
                           │
             ┌─────────────┼─────────────┐
             ▼             ▼             ▼
        Eficiência      Equidade      Robustez
             │             │             │
             └─────────────┼─────────────┘
                           ▼
                    FRONTEIRA DE PARETO
                           │
                           ▼
                    ANÁLISE DE RISCO
                           │
                           ▼
                   RECOMENDAÇÃO FINAL
```

---

# 3. Fase 1 — Reproduzir e validar o baseline

## Objetivo

Reproduzir o modelo convexo apresentado no notebook antes de adicionar qualquer complexidade.

O modelo atual minimiza:

\[
F(z)=\sum_i w_i\|z-a_i\|_2
\]

sujeito às restrições de cobertura, corredor ferroviário e limites da área de estudo.

## Implementação

- Reproduzir as funções de distância;
- Reproduzir a função objetivo;
- Reproduzir as restrições;
- Resolver com SLSQP;
- Validar a solução;
- Executar múltiplos pontos iniciais;
- Verificar as restrições ativas;
- Reproduzir a análise de sensibilidade existente.

## Resultado esperado

A implementação deve reproduzir aproximadamente:

- posição: `(0.4752, -0.1381)`;
- objetivo: `338.6599`;
- distância média ponderada: `3.320 km`;
- Distrito Industrial como restrição de cobertura ativa;
- faixa ferroviária condicionando a solução.

## Critério de aceite

A solução implementada deve apresentar diferença numérica desprezível em relação ao baseline.

---

# 4. Fase 2 — Estruturação dos dados espaciais

## Objetivo

Substituir os nove polos sintéticos por uma representação espacial mais realista da demanda.

## Dados necessários

### Demografia
- população por setor censitário;
- densidade populacional;
- projeção de crescimento.

### Mobilidade
- matriz origem-destino;
- viagens por horário;
- viagens por motivo;
- transporte individual e coletivo.

### Transporte
- linhas de ônibus;
- pontos de parada;
- frequência;
- tempos de viagem;
- pontos de integração.

### Infraestrutura
- traçado ferroviário;
- terrenos;
- propriedades;
- acessos viários.

### Restrições
- áreas ambientais;
- patrimônio;
- zoneamento;
- áreas de risco;
- restrições de construção.

### Economia
- custo de terrenos;
- desapropriação;
- implantação;
- integração;
- operação.

## Resultado

Criar uma base espacial padronizada em que cada unidade de demanda possua:

```text
id
latitude
longitude
população
demanda
horário
categoria
indicadores_sociais
```

---

# 5. Fase 3 — Substituir distância euclidiana por distância em rede

## Problema do baseline

O modelo atual utiliza:

\[
d_i=\sqrt{(X-x_i)^2+(Y-y_i)^2}
\]

Essa formulação é adequada para demonstrar a estrutura convexa, mas não representa necessariamente o deslocamento real.

## Nova abordagem

Calcular:

\[
t_{ij}
\]

onde:

- `i` = origem;
- `j` = estação candidata;
- `t_ij` = tempo real de acesso.

Considerar:

```text
origem
   ↓
caminhada
   ↓
ônibus / transporte
   ↓
estação
   ↓
ferrovia
```

## Indicador principal

Priorizar:

**tempo de viagem ponderado pela demanda**

em vez de apenas distância geométrica.

---

# 6. Fase 4 — Geração de locais candidatos

## Objetivo

Deixar de permitir que o modelo escolha qualquer coordenada `(X,Y)` e trabalhar com locais fisicamente plausíveis.

Criar um conjunto:

\[
J=\{j_1,j_2,\ldots,j_m\}
\]

de locais candidatos.

## Critérios

Um candidato deve considerar:

- proximidade do corredor ferroviário;
- disponibilidade do terreno;
- acesso viário;
- integração com ônibus;
- restrições ambientais;
- zoneamento;
- custo;
- possibilidade de implantação.

## Pré-processamento

Eliminar previamente locais inviáveis.

Isso reduz o espaço de busca e aproxima o modelo das condições reais.

---

# 7. Fase 5 — Modelo de eficiência

Implementar o primeiro modelo operacional:

\[
\min \sum_i w_i t_i
\]

onde:

- `w_i` = demanda;
- `t_i` = tempo de acesso à estação.

## Indicadores

Calcular:

- tempo total ponderado;
- tempo médio ponderado;
- distância média;
- demanda atendida;
- pior tempo;
- quantidade de usuários acima do limite.

Este modelo será o **modelo de eficiência**.

---

# 8. Fase 6 — Modelo de equidade

Implementar a abordagem minimax:

\[
\min t
\]

sujeito a:

\[
t_i\leq t,\quad \forall i
\]

O objetivo é reduzir a pior condição de acesso.

## Indicadores

Comparar com o modelo de eficiência:

- objetivo ponderado;
- média ponderada;
- maior distância/tempo;
- polo/região mais distante;
- posição da estação.

## Resultado esperado

Demonstrar explicitamente o trade-off:

```text
mais eficiência
       ↕
mais equidade
```

---

# 9. Fase 7 — Modelo multiobjetivo

Esta será uma das principais extensões.

Construir uma função como:

\[
\min
\left(
\alpha F_{eficiência}
+
\beta F_{equidade}
+
\gamma F_{custo}
+
\delta F_{social}
\right)
\]

Componentes:

### Eficiência
Tempo total ponderado.

### Equidade
Pior tempo ou medida de desigualdade.

### Custo
Terreno + implantação + integração.

### Social
Penalizações/prioridades para regiões vulneráveis ou estratégicas.

## Importante

Não depender de apenas uma combinação arbitrária de pesos.

Executar vários cenários de pesos.

---

# 10. Fase 8 — Fronteira de Pareto

Variar os pesos dos objetivos.

Exemplo:

```text
α = 1.0 | β = 0.0
α = 0.9 | β = 0.1
α = 0.8 | β = 0.2
...
α = 0.0 | β = 1.0
```

Para cada configuração:

1. resolver o modelo;
2. armazenar localização;
3. armazenar custo;
4. armazenar eficiência;
5. armazenar equidade;
6. identificar soluções dominadas;
7. construir a fronteira de Pareto.

## Resultado

Gerar uma visualização:

```text
Equidade
   ↑
   │           ●
   │        ●
   │     ●
   │  ●
   └────────────────→ Eficiência
```

A recomendação poderá então ser feita sobre um conjunto de alternativas Pareto-ótimas, e não sobre uma única solução arbitrária.

---

# 11. Fase 9 — Modelagem da incerteza

A demanda real não é fixa.

Modelar:

\[
w_i \in [w_i^{min},w_i^{max}]
\]

ou criar cenários:

| Cenário | Hipótese |
|---|---|
| Base | Demanda atual |
| Crescimento | +10% |
| Expansão urbana | +25% |
| Pico | Demanda máxima |
| Mudança modal | Redistribuição |
| Expansão universitária | Aumento em regiões universitárias |

Também considerar incerteza em:

- tempo de viagem;
- crescimento populacional;
- custo;
- disponibilidade de terrenos.

---

# 12. Fase 10 — Otimização robusta

Pergunta principal:

> Qual localização continua sendo boa mesmo quando os dados estiverem errados ou variarem?

Formular, quando adequado:

\[
\min_z \max_{\xi\in\Xi}F(z,\xi)
\]

onde `ξ` representa os parâmetros incertos.

O objetivo deixa de ser encontrar apenas a solução ótima em um cenário e passa a procurar uma solução **robusta**.

---

# 13. Fase 11 — Simulação Monte Carlo

Executar milhares de cenários.

Pseudocódigo:

```text
para cenário = 1 até N:

    gerar demanda
    gerar tempos
    aplicar restrições

    resolver localização

    armazenar:
        localização
        custo
        eficiência
        equidade
        demanda atendida
```

## Indicadores

Calcular:

- média;
- mediana;
- desvio padrão;
- percentil 90/95;
- pior caso;
- probabilidade de violação;
- frequência de escolha de cada candidato.

## Resultado

Identificar não apenas a solução ótima, mas a solução que apresenta **maior estabilidade**.

---

# 14. Fase 12 — Machine Learning para previsão

Machine Learning não será o núcleo da otimização.

Será utilizado para estimar parâmetros.

Exemplo:

\[
\hat D_{i,t}=ML(X_{i,t})
\]

onde a demanda prevista depende de:

- população;
- emprego;
- uso do solo;
- histórico de viagens;
- horário;
- dia da semana;
- crescimento urbano;
- universidades;
- comércio.

## Modelos candidatos

Começar com:

- baseline estatístico;
- Random Forest;
- XGBoost/LightGBM.

Redes neurais só devem ser utilizadas caso o volume e a qualidade dos dados justifiquem.

## Pipeline

```text
Dados históricos
      ↓
Machine Learning
      ↓
Demanda prevista
      ↓
Modelo de otimização
      ↓
Localização
```

---

# 15. Fase 13 — Múltiplas estações

Após validar uma estação:

\[
p=1
\]

testar:

\[
p=2,3,\ldots,k
\]

Objetivo:

determinar o ganho marginal de adicionar novas estações.

Comparar:

```text
1 estação
2 estações
3 estações
...
```

Indicadores:

- cobertura;
- tempo médio;
- pior tempo;
- custo;
- demanda atendida;
- ganho marginal.

---

# 16. Fase 14 — Location + Allocation + Network Design

Evoluir o problema de:

> Onde colocar a estação?

para:

> Onde colocar a estação e como conectar a população a ela?

O modelo poderá considerar simultaneamente:

- localização;
- alocação dos bairros;
- linhas alimentadoras;
- frequência;
- pontos de transferência;
- capacidade.

Arquitetura:

```text
Demanda
   ↓
Estações candidatas
   ↓
Alocação
   ↓
Linhas alimentadoras
   ↓
Frequência
   ↓
Capacidade
   ↓
Custo total
```

Esta etapa representa uma aproximação muito maior de um problema real de planejamento de transporte.

---

# 17. Fase 15 — Análise de sensibilidade

Variar sistematicamente os parâmetros.

Exemplos:

- limite de cobertura;
- demanda;
- custo;
- frequência;
- capacidade;
- faixa ferroviária;
- crescimento populacional;
- tempo de viagem.

Para cada parâmetro:

1. alterar o valor;
2. resolver novamente;
3. registrar a localização;
4. registrar o objetivo;
5. identificar mudança de restrições ativas.

## Objetivo

Descobrir quais premissas realmente controlam a decisão.

---

# 18. Fase 16 — Teste de estabilidade

Executar a otimização a partir de muitos pontos iniciais.

Para modelos convexos:

- soluções devem convergir para a mesma solução global, quando o solver encontra pontos viáveis e a implementação está correta.

Para modelos não convexos:

- soluções diferentes podem surgir;
- comparar mínimos locais;
- avaliar dispersão;
- utilizar múltiplas inicializações;
- considerar métodos globais quando necessário.

## Indicadores

- número de soluções distintas;
- dispersão espacial;
- dispersão do objetivo;
- taxa de convergência;
- violações das restrições.

---

# 19. Fase 17 — Extensão não convexa

O notebook já apresenta uma restrição de exemplo:

\[
\|z-c\|_2\geq r
\]

O exterior de um disco não é convexo.

Essa etapa deve ser usada para demonstrar a diferença entre:

### Modelo convexo
Garantia de ótimo global.

### Modelo não convexo
Possibilidade de múltiplas soluções locais.

## Estratégia

Executar:

- múltiplos pontos iniciais;
- métodos diferentes;
- comparação dos resultados;
- análise de estabilidade.

Não utilizar a mesma interpretação de garantia global do modelo convexo.

---

# 20. Fase 18 — Validação

A solução final precisa passar por quatro níveis de validação.

## Validação matemática

- convexidade;
- restrições;
- convergência;
- ótimo global quando aplicável.

## Validação numérica

- múltiplos pontos iniciais;
- tolerâncias;
- estabilidade;
- sensibilidade.

## Validação dos dados

- qualidade;
- completude;
- consistência;
- representatividade.

## Validação operacional

- possibilidade real de implantação;
- acesso;
- integração;
- capacidade;
- custo.

---

# 21. Dashboard final

O produto final deverá permitir visualizar:

### Mapa

- demanda;
- estações candidatas;
- estação selecionada;
- ferrovia;
- áreas restritas;
- cobertura.

### Indicadores

- demanda atendida;
- tempo médio;
- pior tempo;
- custo;
- equidade;
- robustez.

### Comparação

```text
Eficiência × Equidade × Custo × Robustez
```

### Cenários

- base;
- crescimento;
- pico;
- demanda alterada;
- restrições alteradas.

### Pareto

Permitir identificar as soluções eficientes e comparar alternativas.

---

# 22. Estrutura de código recomendada

Organizar o projeto para não manter tudo em um único notebook.

```text
projeto-estacao/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
│   ├── 01_baseline.ipynb
│   ├── 02_dados_espaciais.ipynb
│   ├── 03_modelo_rede.ipynb
│   ├── 04_multiobjetivo.ipynb
│   ├── 05_incerteza.ipynb
│   ├── 06_robustez.ipynb
│   └── 07_resultados.ipynb
│
├── src/
│   ├── data/
│   ├── features/
│   ├── optimization/
│   ├── simulation/
│   ├── scenarios/
│   └── visualization/
│
├── models/
├── results/
├── reports/
└── README.md
```

---

# 23. Tecnologias

## Python

Base principal.

### Dados
- NumPy
- Pandas

### Visualização
- Matplotlib
- Plotly

### Otimização
- SciPy
- CVXPY
- OR-Tools, caso o problema evolua para programação inteira/rede.

### Geoespacial
- GeoPandas
- Shapely
- NetworkX

### Machine Learning
- scikit-learn
- XGBoost/LightGBM

### Simulação
- NumPy
- SciPy

---

# 24. Ordem de implementação

Não implementar tudo simultaneamente.

## Sprint 1 — Baseline
- reproduzir notebook;
- validar solução;
- automatizar métricas.

## Sprint 2 — Dados
- estruturar demanda;
- estruturar dados espaciais;
- criar pipeline de preparação.

## Sprint 3 — Rede
- substituir distância euclidiana;
- calcular tempos de acesso.

## Sprint 4 — Candidatos
- gerar locais;
- filtrar inviáveis.

## Sprint 5 — Otimização
- eficiência;
- equidade;
- comparação.

## Sprint 6 — Multiobjetivo
- pesos;
- Pareto;
- alternativas.

## Sprint 7 — Incerteza
- cenários;
- Monte Carlo;
- sensibilidade.

## Sprint 8 — Robustez
- otimização robusta;
- ranking de alternativas.

## Sprint 9 — ML
- previsão de demanda;
- integração ML → otimização.

## Sprint 10 — Expansão
- múltiplas estações;
- alocação;
- rede alimentadora.

## Sprint 11 — Produto
- mapas;
- dashboard;
- relatório;
- recomendação gerencial.

---

# 25. Critérios de sucesso

A solução será considerada satisfatória quando:

### Matemática
- o baseline for reproduzido;
- as formulações forem corretamente implementadas;
- a convexidade seja respeitada quando aplicável.

### Computacional
- as soluções sejam estáveis;
- os tempos de execução sejam aceitáveis;
- os resultados sejam reprodutíveis.

### Dados
- as fontes sejam documentadas;
- os dados tenham qualidade suficiente;
- as incertezas sejam explicitadas.

### Decisão
- existam alternativas comparáveis;
- o trade-off entre eficiência e equidade seja mensurável;
- a solução seja testada sob diferentes cenários;
- a recomendação seja robusta.

---

# 26. Resultado final esperado

O projeto não deve terminar com:

> "A estação ótima é o ponto X,Y."

O resultado final deve ser algo como:

```text
ALTERNATIVA A
Máxima eficiência
↓
Menor tempo médio
Maior concentração de benefício

ALTERNATIVA B
Compromisso
↓
Pequena perda de eficiência
Grande ganho de equidade
Alta robustez

ALTERNATIVA C
Máxima equidade
↓
Menor pior tempo
Maior custo
```

A recomendação final deverá identificar qual alternativa apresenta o melhor compromisso entre:

\[
\boxed{
Eficiência +
Equidade +
Viabilidade +
Custo +
Robustez
}
\]

---

# 27. Princípio central do projeto

A arquitetura deve seguir uma progressão controlada:

\[
\boxed{
Modelo Convexo
\rightarrow
Dados Espaciais
\rightarrow
Rede de Transporte
\rightarrow
Multiobjetivo
\rightarrow
Incerteza
\rightarrow
Robustez
\rightarrow
ML
\rightarrow
Decisão
}
\]

Cada etapa deve ser validada contra a anterior.

**Não começar pelo modelo mais sofisticado.**

Primeiro provar que o modelo simples funciona. Depois aumentar gradualmente a complexidade, garantindo que cada nova camada agregue realismo ou capacidade de decisão mensurável.

O ML será utilizado principalmente para **prever parâmetros**, enquanto o núcleo da decisão permanecerá em **Pesquisa Operacional + Otimização + análise espacial + modelagem de incerteza**.
