# Laboratório de IA Científica

## Visão Geral
Este projeto implementa um laboratório de Inteligência Artificial Científica, focado em validação, segurança, evolução autônoma do conhecimento e aprendizado contínuo. Ele integra técnicas de NLP, embeddings, validação cruzada de fontes, memória vetorial, análise causal, autoavaliação, monitoramento de recursos e modo sono, tudo em português.

---

## Justificativas e Embasamento Científico

### 1. Memória Vetorial com FAISS
- **Por que FAISS?** FAISS é uma biblioteca de busca vetorial desenvolvida pelo Facebook AI Research, otimizada para alta performance e escalabilidade. Permite buscas semânticas rápidas e eficientes, essenciais para sistemas de IA que lidam com grandes volumes de conhecimento.
- **Embasamento:** Busca vetorial é o estado da arte em recuperação de informação semântica, superando métodos tradicionais de busca por palavras-chave. O uso de embeddings permite capturar relações profundas entre conceitos científicos.

### 2. Validação Cruzada de Fontes
- **Por que múltiplas fontes?** A ciência exige validação rigorosa. O sistema consulta Wikipedia, arXiv, Semantic Scholar, Web e PDFs para garantir que o conhecimento armazenado seja confiável e verificável.
- **Embasamento:** Validação cruzada é um princípio fundamental do método científico, reduzindo vieses e aumentando a robustez das informações.

### 3. Embeddings e Modelos NLP
- **Por que usar embeddings?** Embeddings transformam texto em vetores numéricos, permitindo comparação semântica e agrupamento de conceitos. O modelo escolhido (GPT2-small-portuguese) é leve, compatível com CPUs e treinado em português, garantindo acessibilidade e performance.
- **Embasamento:** Embeddings são amplamente utilizados em NLP moderno (Mikolov et al., 2013; Devlin et al., 2018), sendo essenciais para tarefas de busca, classificação e síntese de conhecimento.

### 4. Modo Sono e Aprendizado Autônomo
- **Por que aprendizado autônomo?** Sistemas de IA devem evoluir sem supervisão constante, consolidando conhecimento, detectando lacunas e aprendendo de novas fontes.
- **Embasamento:** Aprendizado contínuo e autônomo é inspirado em sistemas de aprendizado humano e em pesquisas de lifelong learning (Thrun & Mitchell, 1995).

### 5. Correção e Atualização de Conceitos
- **Por que permitir correções?** O conhecimento científico é dinâmico. Permitir correções garante que a base de dados permaneça atualizada e livre de erros.
- **Embasamento:** A revisão e correção são práticas essenciais em ciência, promovendo evolução e refinamento do saber.

### 6. Grafo de Conhecimento
- **Por que grafos?** Grafos representam relações entre conceitos, facilitando visualização, análise de conexões e descoberta de novos insights.
- **Embasamento:** Grafos de conhecimento são amplamente usados em IA (Google Knowledge Graph, 2012) para organizar e conectar informações de forma estruturada.

### 7. Autoavaliação e Dashboard
- **Por que autoavaliação?** Medir o progresso é fundamental para qualquer sistema de aprendizado. O dashboard permite acompanhar taxa de melhoria, metas e cobertura de conceitos.
- **Embasamento:** Avaliação contínua é recomendada em sistemas educacionais e de IA para garantir evolução e identificar pontos de melhoria.

### 8. Monitoramento de Recursos
- **Por que monitorar recursos?** IA exige uso intensivo de memória e CPU. O monitor previne falhas, otimiza desempenho e garante estabilidade do laboratório.
- **Embasamento:** Monitoramento proativo é prática recomendada em engenharia de software para sistemas críticos e de alta disponibilidade.

### 9. Estrutura Segura e Portátil
- **Por que diretórios e permissões?** Garantir segurança dos dados, portabilidade e recuperação automática em caso de falhas é essencial para ambientes científicos.
- **Embasamento:** Princípios de segurança e resiliência são fundamentais em sistemas de pesquisa e produção.

---

## Novidades e Melhorias (v7.0)
- **Modo Sono de Aprendizado Contínuo**: O sistema pode entrar em modo de aprendizado autônomo, consolidando e evoluindo o conhecimento sem intervenção do usuário.
- **Autoavaliação Mensal**: Avaliação periódica do progresso de aprendizado, com dashboard visual e ajuste dinâmico de metas.
- **Validação Cruzada Robusta**: Todo conhecimento é validado por múltiplas fontes (Wikipedia, arXiv, Web, PDFs, Semantic Scholar), aumentando a confiabilidade.
- **Consolidação Preventiva**: O sistema monitora recursos e consolida conhecimento automaticamente em caso de risco ou uso elevado.
- **Dashboard de Progresso**: Visualização do progresso de aprendizado, taxa de melhoria e metas atingidas.
- **Correção e Atualização de Conceitos**: Permite corrigir e atualizar conhecimentos já armazenados.
- **Grafo de Conhecimento Dinâmico**: Visualização gráfica dos principais conceitos e suas relações.
- **Registro Científico Detalhado**: Todas as interações são registradas em logs diários para análise posterior.
- **Interface de Comando Expandida**: Novos comandos para ensinar, corrigir, resumir, validar, carregar PDFs, visualizar grafo, monitorar recursos, consolidar, avaliar e controlar o modo sono.
- **Memória Vetorial com FAISS**: Armazenamento eficiente, busca semântica, correção automática e consolidação periódica.
- **Aprendizado Autônomo e Evolução**: O sistema propõe hipóteses, detecta lacunas, gera perguntas criativas e aprende de forma contínua.
- **Segurança e Portabilidade**: Estrutura de diretórios segura, controle de permissões, uso de variáveis de ambiente e logs detalhados.

---

## Estrutura do Projeto
- **ia_cientist.py**: Núcleo do laboratório, com todas as classes e funções principais.
- **requirements.txt**: Dependências do projeto.
- **ia_lab/**: Diretório de dados, logs, modelos e PDFs.
  - **pdf_library/**: Biblioteca de PDFs científicos.
  - **logs/**: Logs diários e imagens do grafo.
  - **model_cache/**: Cache de modelos NLP.
  - **ia_state.joblib**: Estado persistente da memória científica.
  - **learning_assessment.json**: Histórico de avaliações e metas.

---

## Funcionamento
1. **Inicialização Segura**: Configura ambiente, cria diretórios, carrega modelo otimizado para CPU e restaura estado anterior.
2. **Interação Científica**: Usuário pode ensinar, corrigir, validar, resumir, explorar conhecimento e controlar o modo sono.
3. **Validação Cruzada**: Todo novo conhecimento é validado por múltiplas fontes científicas e web.
4. **Memória Vetorial**: Armazenamento eficiente com FAISS, correção automática e consolidação periódica.
5. **Autoavaliação e Progresso**: O sistema se autoavalia mensalmente, ajusta metas e exibe dashboard de progresso.
6. **Monitoramento de Recursos**: Monitora uso de memória, CPU, tempo operacional e interações, com alertas preventivos.
7. **Evolução Autônoma**: O laboratório aprende, corrige e evolui de forma autônoma, propondo novas questões e hipóteses.
8. **Modo Sono**: Aprendizado contínuo e autônomo, podendo ser ativado/desativado pelo usuário.
9. **Registro Científico**: Todas as interações, análises e alertas são registrados para auditoria e pesquisa.

---

## Principais Classes e Funções
- **ScientificMemory**: Memória vetorial, correção, consolidação, extração de palavras-chave, grafo de conhecimento, registro de uso e impacto.
- **KnowledgeValidator**: Validação cruzada de conceitos por múltiplas fontes (Wikipedia, arXiv, Semantic Scholar, Web, PDFs).
- **AutonomousCuriosity**: Detecta lacunas, gera hipóteses causais, perguntas criativas e questões de pesquisa.
- **AutonomousLearningSystem**: Aprendizado autônomo, modo sono, evolução contínua, busca ativa de novos conhecimentos.
- **LearningEvaluator**: Autoavaliação, cálculo de melhoria, dashboard de progresso, ajuste dinâmico de metas.
- **LabResourceMonitor**: Monitoramento de recursos, alertas preventivos, registro de interações e uptime.
- **Funções Científicas**: Resposta científica estruturada, resumo, limpeza de contexto, registro de interações, geração de explicações.

---

## Fluxo de Uso
1. **Inicie o sistema**: Execute o script principal. O laboratório será inicializado, restaurando o estado anterior.
2. **Ensine ou corrija**: Use comandos para adicionar ou corrigir conhecimento.
3. **Valide conceitos**: Solicite validação cruzada para garantir confiabilidade.
4. **Explore e sintetize**: Gere resumos, visualize o grafo, monitore recursos e avalie o progresso.
5. **Ative o modo sono**: Permita que o sistema aprenda e evolua de forma autônoma.
6. **Encerre com segurança**: O estado é salvo automaticamente ao sair.

---

## Exemplos de Comandos
- `ensinar O que é entropia?`: Adiciona definição de entropia.
- `corrigir entropia é medida de desordem`: Corrige o conceito de entropia.
- `resumo física quântica`: Gera síntese sobre física quântica.
- `validar inteligência artificial`: Valida o conceito com fontes externas.
- `carregar_pdf /caminho/para/artigo.pdf`: Adiciona conhecimento de um PDF.
- `grafo`: Visualiza o grafo de conhecimento.
- `dormir`: Ativa modo sono para aprendizado autônomo.
- `acordar`: Retorna ao modo interativo.
- `avaliar`: Executa autoavaliação científica.
- `progresso`: Exibe dashboard visual do aprendizado.
- `sair`: Salva e encerra o laboratório.

---

## Dicas Avançadas
- **Personalize as variáveis de ambiente** para usar APIs externas (Google, Semantic Scholar).
- **Adicione PDFs científicos** à pasta `pdf_library` para enriquecer a base de conhecimento.
- **Monitore os logs** em `ia_lab/logs/` para auditoria e análise de desempenho.
- **Ajuste o parâmetro de memória máxima** no monitor para ambientes com menos recursos.
- **Utilize o modo sono** para aprendizado contínuo em servidores ou ambientes de pesquisa.

---

## Segurança e Portabilidade
- Estrutura de diretórios segura, permissões controladas e fallback para armazenamento local.
- Estado persistente e recuperação automática em caso de falhas ou interrupções.
- Logs detalhados para rastreabilidade e auditoria científica.

---

## Extensibilidade
- O sistema pode ser expandido para novas fontes de validação, modelos NLP, integrações com bancos de dados científicos e visualizações avançadas.
- Classes e funções são modularizadas para facilitar manutenção e evolução.

---

## Troubleshooting
- **Problemas de memória**: Reduza o tamanho máximo da memória ou consolide manualmente.
- **Falha ao carregar modelo**: Verifique permissões e espaço em disco na pasta `model_cache`.
- **Erro ao validar web**: Configure corretamente as chaves de API nas variáveis de ambiente.
- **Problemas com PDFs**: Certifique-se que o arquivo está em `pdf_library` e que o Tesseract está instalado para OCR.

---

## Cenários de Aplicação
- Pesquisa científica autônoma.
- Laboratório de ensino de IA.
- Auditoria e validação de conhecimento científico.
- Sistemas de recomendação e síntese de literatura.
- Ferramenta de apoio para pesquisadores e estudantes.

---

## Requisitos
- Python 3.8+
- Instalar dependências do `requirements.txt`
- Linux recomendado para melhor compatibilidade

---

## Licença
Projeto acadêmico, livre para uso e modificação.

---

## Autor
Guilherme (projeto original)

---

## Contato
Para dúvidas, sugestões ou colaborações, entre em contato pelo GitHub ou e-mail do autor.
