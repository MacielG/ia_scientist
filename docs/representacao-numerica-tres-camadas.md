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

## Taxonomia aberta (requisito de Guilherme, 20/12/2026 ~20:41)

**O medo dele, nas palavras dele:** "espero que não tenha caído no meio de tipificar cada classe — aí só calcula dentro de classes conhecidas, sem aprender conceito novo." Diagnóstico confirmado no código: as camadas 1–2 **são** independentes da taxonomia (conceito novo ganha vetor e geometria sem classe), mas a taxonomia em si **não crescia** — conceito de área nova caía em "Outros conceitos" sem mecanismo de promoção. Buraco fechado assim:

1. **Conceito novo entra SEMPRE computável** — fato com área `None` não bloqueia nada: o conceito ganha vetor, coordenadas e vizinhos, classificado ou não; sem classe, fica no grupo declarado "Outros conceitos".
2. **Auditoria periódica** (`auditoria_taxonomia`): examina "Outros" e os alertas abertos. Aglomerado residual com coerência interna (vizinhos mútuos nos eixos + fatos compartilhados) gera **PROPOSTA** de nova subárea/área, registrada com evidência — e **aprovação humana (do Guilherme) é obrigatória antes de virar classe; o sistema nunca cria classe sozinho**.
3. **Alertas alimentam a mesma fila:** par de áreas com ≥3 alertas abertos vira proposta de revisão taxonômica.

**Como a taxonomia cresce sem deixar de ser âncora:** ela só cresce por proposta evidenciada + aprovação; enquanto não aprovada, a matemática continua livre (camadas 1–2) e a âncora continua sendo a taxonomia vigente — crescimento é deliberado, não emergente automático.

**Estado medido (20/12/2026):** base atual com **0 de 165 conceitos em "Outros"** (o corpus é todo fundacional) e **7 propostas de revisão taxonômica aguardando o Guilherme** (alertas recorrentes: Física×Biologia 7+3, Matemática×Física 5+3, Matemática×Química 4, Química×Biologia 3, Química×Física 3, Física×Matemática 3 — pares direcionados). **Prova do mecanismo:** num cenário com 4 fatos de uma área nova (astronomia) entrando sem classe, os 13 conceitos novos ficaram computáveis em "Outros" e a auditoria propôs 4 aglomerados candidatos (fragmentados — a fusão deles numa área só é exatamente o passo humano de aprovação), com **0 classes criadas automaticamente**.

## Decisão sobre as 7 propostas (Guilherme, 20/12/2026 ~20:59) — pontes monitoradas

**Aprovada a opção 1: NENHUMA classe nova agora.** As 5 interfaces — **Física×Biologia, Matemática×Física, Matemática×Química, Química×Biologia, Química×Física** — ficam registradas como **PONTES INTERDISCIPLINARES MONITORADAS** no desenho e na auditoria (`PONTES_MONITORADAS` no código). As 7 propostas (pares direcionados dessas 5 interfaces) ficam marcadas **DECIDIDAS** nesse sentido — pontes, não classes. **Nenhuma subárea-ponte é criada nesta rodada.**

**Gatilho de reauditoria:** quando o corpus crescer (nova expansão de fatos), a auditoria roda de novo sobre as pontes e reporta se alguma virou candidata real a classe.

**Fundamentação registrada:** a estabilidade fina medida é de **0,052** — tipificar agora seria jaula sobre ruído (o risco que o próprio Guilherme nomeou ao pedir a taxonomia aberta).
