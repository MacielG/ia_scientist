# Representação numérica em três camadas — desenho (v2, base profunda)

**Ideia e autoria: Guilherme Maciel, 20/12/2026** — hash numérico no lugar das palavras/conceitos para calcular eixos e campos matemáticos; refino dele, no mesmo dia: **associar a semântica e a taxonomia**. A ordem de construir o restante também é dele (20/12/2026 ~20:33).

## Base de fatos (frente 1)
Corpus em `fatos_base.py`: **33 fatos fundacionais** — Matemática 8, Física 8, Química 8, Biologia 9 — fatos básicos verdadeiros e verificáveis de ensino médio. **Origem declarada de todos:** "conhecimento fundamental (conteúdo básico de ensino médio, redigido nesta base; origem genérica declarada, sem referência bibliográfica específica)". Origem genérica se declara como genérica: nenhuma referência específica é inventada.

## Taxonomia com profundidade (frente 2)
Caminho explícito por conceito: **área → subárea → conceito** (20 subáreas: Álgebra, Geometria, Citologia, Eletricidade etc.). O conceito herda área/subárea do fato fundacional em que aparece primeiro.

## Relações tipadas (frente 3) — regras declaradas ANTES de extrair
No cabeçalho de `representacao_numerica.py`: **é-um** ("<sujeito> é um/uma <classe>"), **parte-de** ("faz parte de/do/da"), **causa** (verbo causal explícito: converte, produz, causa, gera). Cada relação carrega o fato-fonte como evidência. Resultado: **24 relações — 18 é-um, 2 parte-de, 4 causa**.
**Limites registrados:** tipos sem regra confiável neste texto (precede, mede-se-em, localizado-em) NÃO são extraídos; a extração por padrão é ruidosa em adjetivos/verbos genéricos (ex.: sujeito "primeiro" numa é-um) — relação tipada é hipótese com evidência, conferível no fato-fonte, não verdade automática.

## Eixos e estabilidade (frente 4) — números da execução sobre a base profunda
- 33 fatos → **165 conceitos**; variância dos eixos SVD 1–3: **9,0% · 8,2% · 7,4% (soma 24,6%)** — menor por eixo que na demonstração de 6 fatos, como esperado com vocabulário maior: os eixos se repartem.
- **Coerência de ramo: 0,707** — 70,7% dos 3 vizinhos mais próximos de cada conceito estão na mesma área dele.
- **Alertas distância × taxonomia: 41** (de 165 conceitos) — destinos: **7 ruído lexical** (termo genérico compartilhado) e **34 alertas abertos** (ponte possível sem fato que a declare; nenhum promovido a relação).
- **Estabilidade split-half (divisão estratificada): Jaccard médio dos vizinhos = 0,052** sobre 23 conceitos comuns — **LIMITE DECLARADO:** com 1–2 fatos por conceito, a vizinhança fina NÃO é estável entre metades do corpus; a geometria vale como leitura desta base completa (coerência 0,707), não como estrutura que sobreviva a qualquer recorte. Estabilidade maior exige corpus com mais fatos por conceito — é o gargalo medido, não opinião.

## O que o número representa — e o que NÃO representa
Representa identidade estável + uso observado nesta base. Não representa significado em si, verdade científica nem relação não declarada por um fato. Divergência entre camadas: prevalece a taxonomia para estrutura, a estatística como sinal, o fato para relação tipada — alertas ficam registrados com destino.

## Prints (frente 5)
Regenerados da execução sobre a base profunda: grafo taxonômico agrupado por ramo (área → subárea → conceito + co-ocorrência ≥ 2) e mapa de eixos (posição = SVD, cor = área) — publicados na página do projeto no portfólio.
