# Representação numérica em três camadas — desenho

**Ideia e autoria: Guilherme Maciel, 20/12/2026** — "criar um hash numérico que faça o lugar das palavras/conceitos, pra poder calcular eixos de inúmeras formas e em campos matemáticos sobre essa representação", com o refino dele, no mesmo dia: **"tem que associar a semântica e a taxonomia."**

## As três camadas (acopladas, nenhuma sozinha basta)

1. **Numérica (identidade):** cada conceito vira um vetor determinístico por *feature hashing* (MD5 dos trigramas do nome, dimensão fixa 64, com sinal). É estável entre processos e barato. **Hash puro dá identidade, não significado** — dois conceitos parecidos no nome não ficam perto por isso, e é assim de propósito.
2. **Estatística (geometria do uso):** a linha do conceito na matriz de co-ocorrência (conceitos extraídos do mesmo fato) é propagada pelos vetores-hash dos vizinhos e somada ao vetor de identidade. Sobre a matriz resultante, SVD/PCA calcula **eixos matemáticos reais**: cada conceito ganha coordenadas, distâncias, vizinhança, densidade e centroide.
3. **Semântico-taxonômica (âncora):** cada conceito carrega seu caminho taxonômico explícito — área → conceito — derivado dos fatos de fonte `conhecimento_fundamental` (a área é a primeira palavra do fato fundacional em que o conceito aparece; sem fato fundacional, "Outros conceitos", declarado). Relações **tipadas** só entram quando o fato as sustenta (neste protótipo: `pode-causar/participa-de` apenas em fatos com verbo causal explícito — converte/produz/causa).

## Como se amarram

- Eixos e campos são calculados **também por ramo taxonômico**: centroide de cada área, força de campo por área, eixo dominante de um fato novo (projeção do fato nos eixos, lida junto do ramo).
- Conceitos **herdam a semântica da área**: a cor/grupo no grafo e nos mapas é a taxonomia, nunca o cluster numérico sozinho.
- O layout do grafo deriva das coordenadas **dentro** da estrutura taxonômica (raízes no topo), não o contrário.

## Quando as camadas divergem (regra de prevalência)

| Divergência | O que prevalece | O que acontece |
|---|---|---|
| Distância numérica aproxima conceitos de áreas diferentes | **Taxonomia** — a proximidade NÃO vira relação | Registra-se um **alerta** (`alertas()`): candidato a ruído (ex.: verbo genérico compartilhado) ou a ponte real entre áreas — só vira relação se um fato a declarar |
| Taxonomia agrupa, mas a estatística afasta | **Estatística como sinal, taxonomia como estrutura** | O conceito fica no ramo, marcado como periférico no campo da área |
| Relação tipada sem apoio estatístico | **O fato** (relação declarada vale) | A aresta existe com o tipo do fato; a espessura estatística é registrada à parte |
| Fato novo sem ramo | Nenhuma camada inventa | Grupo declarado "Outros conceitos" até um fato fundacional o ancorar |

## O que o número representa — e o que NÃO representa

Representa: identidade estável do conceito **nesta base** + o uso observado dele **nestes fatos** (com quem co-ocorre, em que ramo está).
Não representa: significado em si, verdade científica, similaridade semântica universal, nem qualquer relação que um fato não declare. Trocar a base muda a geometria — o número é da base, não do mundo.

## Prova do protótipo (execução nesta VM, 20/12/2026)

Base de demonstração: 6 fatos (4 fundacionais + fotossíntese + ciclo da água) → **45 conceitos**.
- Variância explicada dos eixos SVD 1–3: **30,3% · 16,8% · 14,8%**.
- Vizinhos de *fotossíntese* nos eixos: luz (0,086), solar (0,092), plantas (0,118) — vizinhança do próprio fato, como esperado.
- Vizinhos de *célula*: unidade (0,084), organismos (0,113), funcional (0,173).
- Centroides por área calculados para os 5 ramos (Biologia, Física, Matemática, Química, Outros conceitos).
- Relações tipadas de causa: 21 pares, só dos fatos com verbo causal explícito.
- **Alertas distância × taxonomia: 1** — *estuda* (Matemática) mais perto de *organismos* (Biologia): verbo genérico presente em dois fatos fundacionais; registrado como alerta, **não** promovido a relação. É a regra de divergência funcionando.
- Artefato visual: mapa de eixos (posição = coordenadas SVD; cor = ramo taxonômico) gerado pela execução — publicado na página do projeto no portfólio.

## Próximos cálculos que a representação abre (desenho, não promessa)

Deriva de conceito no tempo (coordenadas entre versões da base), força de campo por área, eixo dominante de um fato novo antes de indexá-lo, e pontes entre áreas validadas por fato (nunca só por distância).
