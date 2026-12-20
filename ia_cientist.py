import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
import os
import psutil
import time
from collections import deque
import re
import sys
import math
from datetime import datetime, timedelta
import threading
import itertools
import wikipediaapi
import arxiv
import PyPDF2
import requests
from bs4 import BeautifulSoup
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
from dowhy import CausalModel
import json
import hashlib
from joblib import dump, load
import faiss
from sklearn.metrics.pairwise import cosine_similarity
import pytesseract
from PIL import Image
import fitz
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import shutil
import gc
import logging
from functools import lru_cache
from sklearn.cluster import KMeans
import umap

# ================================================================
# CONFIGURAÇÃO SEGURA E PORTÁTIL
# ================================================================
# Configurar logging
logging.basicConfig(
    filename='ia_scientist.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Usar variáveis de ambiente com fallbacks
IA_PARTITION = os.getenv('IA_PARTITION', os.path.join(os.getcwd(), 'ia_lab'))
PDF_DIR = os.path.join(IA_PARTITION, "pdf_library")
LOG_DIR = os.path.join(IA_PARTITION, "logs")
MEMORY_FILE = os.path.join(IA_PARTITION, "ia_state.joblib")
ASSESSMENT_FILE = os.path.join(IA_PARTITION, "learning_assessment.json")
MODEL_CACHE = os.path.join(IA_PARTITION, "model_cache")
KNOWLEDGE_GRAPH_FILE = os.path.join(IA_PARTITION, "knowledge_graph.json")

# Chaves para API (configurar em variáveis de ambiente)
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
SEARCH_ENGINE_ID = os.getenv('SEARCH_ENGINE_ID')
SEMANTIC_SCHOLAR_API_KEY = os.getenv('SEMANTIC_SCHOLAR_API_KEY')

# Animação de "Pensando..."
def animate_thinking(stop_event, message="Pensando..."):
    """Exibe uma animação durante operações de processamento"""
    spinner = itertools.cycle(['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'])
    while not stop_event.is_set():
        sys.stdout.write(f"\r{message} {next(spinner)}")
        sys.stdout.flush()
        time.sleep(0.1)
    sys.stdout.write("\r" + " " * 50 + "\r")
    sys.stdout.flush()

def setup_scientific_environment():
    """Configura o ambiente de disco otimizado para operações de IA"""
    try:
        # Criar estrutura de diretórios
        os.makedirs(IA_PARTITION, exist_ok=True)
        os.makedirs(LOG_DIR, exist_ok=True)
        os.makedirs(MODEL_CACHE, exist_ok=True)
        os.makedirs(PDF_DIR, exist_ok=True)
        
        # Configurar permissões
        os.chmod(IA_PARTITION, 0o775)
        return True
    
    except PermissionError as e:
        logging.error(f"Erro de permissão: {str(e)}")
        print(f"⚠️ Erro de permissão: {str(e)}. Verifique o acesso ao diretório.")
        print("🔬 Continuando com armazenamento local...")
        return False

# ================================================================
# SISTEMA DE MODELO OTIMIZADO PARA CPU
# ================================================================
def load_optimized_model():
    """Carrega o modelo com otimizações específicas para hardware antigo"""
    model_name = "pierreguillou/gpt2-small-portuguese"
    
    # Configurar ambiente PyTorch para CPU
    torch.set_num_threads(1)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    
    # Iniciar animação de carregamento
    stop_event = threading.Event()
    anim_thread = threading.Thread(target=animate_thinking, args=(stop_event, "Carregando modelo..."))
    anim_thread.start()
    
    try:
        # Carregar tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=MODEL_CACHE if os.path.isdir(MODEL_CACHE) else None
        )
        tokenizer.pad_token = tokenizer.eos_token
        
        # Configurações para economia de memória
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            device_map={"": "cpu"},
            cache_dir=MODEL_CACHE if os.path.isdir(MODEL_CACHE) else None
        )
        
        model.eval()
        
        stop_event.set()
        anim_thread.join()
        print("🧠 Modelo científico carregado com otimizações de compatibilidade")
        logging.info("Modelo carregado com sucesso")
        return model, tokenizer
    
    except Exception as e:
        stop_event.set()
        anim_thread.join()
        logging.error(f"Erro ao carregar modelo: {str(e)}")
        print(f"⚠️ Erro ao carregar modelo: {str(e)}")
        raise

# ================================================================
# VALIDAÇÃO DE CONHECIMENTO ROBUSTECIDA (CORRIGIDA)
# ================================================================
class KnowledgeValidator:
    def __init__(self):
        self.wiki = wikipediaapi.Wikipedia(
            language='pt',
            extract_format=wikipediaapi.ExtractFormat.WIKI,
            user_agent="ScientificAI/1.0"
        )
        self.cache = {}
        self.observational_data = {}
        self.session = self._create_retry_session()
        self.validation_depth = 0  # Contador de profundidade de validação
    
    def _create_retry_session(self):
        """Cria sessão com mecanismo de retentativa para APIs externas"""
        session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session
    
    def validate_wikipedia(self, query, memory):
        """Valida conhecimento usando Wikipedia"""
        if query in self.cache:
            return self.cache[query]
            
        try:
            page = self.wiki.page(query)
            if page.exists():
                summary = page.summary[:500]
                source = f"Wikipédia: {page.fullurl}"
                # Prevenir recursão infinita
                if self.validation_depth < 3:
                    memory.add(f"Wikipédia: {summary}", source=source, importance=0.9, validate=False)
                result = {"source": source, "text": summary, "type": "wikipedia"}
                self.cache[query] = result
                return result
        except Exception as e:
            logging.warning(f"Erro na consulta à Wikipedia: {str(e)}")
            print(f"⚠️ Erro na consulta à Wikipedia: {str(e)}")
        return None
    
    def validate_arxiv(self, query):
        """Valida conhecimento usando arXiv com tratamento de erros."""
        try:
            client = arxiv.Client()
            search = arxiv.Search(
                query=query,
                max_results=2,
                sort_by=arxiv.SortCriterion.Relevance
            )
            
            results = []
            # Corrigindo o loop de resultados
            for result in client.results(search):
                summary = result.summary[:500] if result.summary else ""
                results.append({
                    "source": f"arXiv: {result.entry_id}",
                    "text": summary,
                    "type": "arxiv"
                })
            
            return results if results else None
        except Exception as e:
            logging.warning(f"Erro na consulta ao arXiv: {str(e)}")
            print(f"⚠️ Erro na consulta ao arXiv: {str(e)}")
        return None
    
    def validate_semantic_scholar(self, query):
        """Busca conhecimento no Semantic Scholar"""
        try:
            headers = {'x-api-key': SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else {}
            url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={query}&limit=2"
            response = self.session.get(url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                results = []
                for paper in data.get('data', [])[:2]:
                    title = paper.get('title', '')
                    abstract = paper.get('abstract', '')[:300]
                    url = paper.get('url', '')
                    results.append({
                        "source": f"Semantic Scholar: {url}",
                        "text": f"{title}: {abstract}",
                        "type": "semantic_scholar"
                    })
                return results
        except Exception as e:
            logging.warning(f"Erro na consulta ao Semantic Scholar: {str(e)}")
            print(f"⚠️ Erro na consulta ao Semantic Scholar: {str(e)}")
        return None
    
    def validate_web(self, query):
        """Busca conhecimento em fontes científicas com API oficial"""
        try:
            # 1. Tentar Semantic Scholar
            scholar_results = self.validate_semantic_scholar(query)
            if scholar_results:
                return scholar_results[0]
            
            # 2. Tentar API Google Custom Search se disponível
            if GOOGLE_API_KEY and SEARCH_ENGINE_ID:
                api_url = f"https://www.googleapis.com/customsearch/v1?key={GOOGLE_API_KEY}&cx={SEARCH_ENGINE_ID}&q={query}&num=1"
                response = self.session.get(api_url, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if data.get('items'):
                        item = data['items'][0]
                        return {
                            "source": f"Web: {item['link']}",
                            "text": f"{item['title']}: {item['snippet'][:300]}",
                            "type": "web_api"
                        }
            
            return None
        except Exception as e:
            logging.warning(f"Erro na busca web: {str(e)}")
            print(f"⚠️ Erro na busca web: {str(e)}")
        return None
    
    def cross_validate(self, query, memory):
        """Valida conhecimento cruzando múltiplas fontes com limite de profundidade"""
        # Prevenir recursão infinita
        if self.validation_depth >= 5:
            return {"status": "não validado (profundidade máxima)", "sources": []}
            
        self.validation_depth += 1
        logging.info(f"Validando conhecimento: {query}")
        print(f"🔍 Validando conhecimento: {query}")
        
        sources = []

        # Validar com Wikipedia
        wiki_result = self.validate_wikipedia(query, memory)
        if wiki_result:
            sources.append(wiki_result)
        
        # Validar com arXiv (para tópicos técnicos)
        arxiv_results = self.validate_arxiv(query)
        if arxiv_results:
            sources.extend(arxiv_results)
        
        # Validar com busca acadêmica
        web_result = self.validate_web(query)
        if web_result:
            sources.append(web_result)
        
        # Adicionar resultados à memória (sem disparar nova validação)
        if sources:
            validation_text = f"Validação cruzada para '{query}' encontrada em {len(sources)} fontes"
            memory.add(validation_text, source="validação", importance=1.2, validate=False)
            
            # Consolidar informações
            consolidated = "\n".join([f"- {s['source']}: {s['text'][:100]}..." for s in sources])
            memory.add(f"Consolidado para '{query}':\n{consolidated}", 
                      source="validação", importance=1.1, validate=False)
            
            result = {
                "status": "validado" if len(sources) >= 2 else "parcialmente validado",
                "sources": sources
            }
        else:
            memory.add(f"Validação falhou para '{query}'", source="validação", importance=0.7, validate=False)
            result = {"status": "não validado", "sources": []}
        
        self.validation_depth -= 1
        return result
    
    def _extract_with_ocr(self, file_path):
        """Extrai texto de PDF usando OCR (fallback para imagens)"""
        try:
            # Verificar disponibilidade do Tesseract
            try:
                pytesseract.get_tesseract_version()
            except EnvironmentError:
                print("⚠️ Tesseract OCR não está instalado ou não foi encontrado.")
                return ""
                
            text = ""
            doc = fitz.open(file_path)
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                pix = page.get_pixmap()
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                text += pytesseract.image_to_string(img) + "\n"
            return text
        except Exception as e:
            logging.error(f"Erro no OCR: {str(e)}")
            print(f"⚠️ Erro no OCR: {str(e)}")
            return ""
    
    def read_pdf(self, file_path, memory):
        """Processa e extrai conhecimento de arquivos PDF com fallback OCR"""
        try:
            # Verificar caminho seguro
            if not file_path.startswith(PDF_DIR):
                print("⚠️ Tentativa de acesso a arquivo fora do diretório permitido")
                return None
                
            # Primeira tentativa: extração textual padrão
            with open(file_path, "rb") as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                
                # Se texto insuficiente, tentar OCR
                if len(text) < len(reader.pages) * 50:  # Limite empírico
                    ocr_text = self._extract_with_ocr(file_path)
                    if ocr_text:
                        text += "\n[OCR]\n" + ocr_text
                
                if text:
                    # Extrair os primeiros 500 caracteres para memória
                    summary = text[:500]
                    source = f"PDF: {os.path.basename(file_path)}"
                    # Não validar automaticamente conteúdo de PDF
                    memory.add(f"Conteúdo de PDF: {summary}", source=source, importance=0.85, validate=False)
                    
                    # Adicionar ao cache
                    self.cache[file_path] = text
                    
                    return {"source": source, "text": text}
        except Exception as e:
            logging.error(f"Erro ao ler PDF: {str(e)}")
            print(f"⚠️ Erro ao ler PDF: {str(e)}")
        return None

# ================================================================
# CURIOSIDADE AUTÔNOMA COM DADOS REAIS
# ================================================================
class AutonomousCuriosity:
    def __init__(self, memory):
        self.memory = memory
        self.knowledge_gaps = {}
        self.hypotheses = []
        self.last_analysis = time.time()
        self.question_templates = [
            "Como você explicaria '{concept}' de forma científica?",
            "Qual relação existe entre '{concept1}' e '{concept2}'?",
            "Que experimentos poderiam validar teorias sobre '{concept}'?",
            "Quais são os princípios fundamentais por trás de '{concept}'?"
        ]
        self.interaction_count = 0
        self.clusters = {}
        self.last_clustering = 0
    
    def detect_knowledge_gaps(self, response, query):
        """Detecta lacunas no conhecimento científico"""
        uncertainty_indicators = [
            "não sei", "incerto", "desconhecido", "não tenho dados", 
            "preciso pesquisar", "não tenho certeza", "não conheço", "não tenho informações"
        ]
        
        if any(indicator in response.lower() for indicator in uncertainty_indicators):
            concepts = re.findall(r'\b\w{4,}\b', query)
            if concepts:
                main_concept = concepts[0]
                self.knowledge_gaps[main_concept] = self.knowledge_gaps.get(main_concept, 0) + 1
                return f"🔍 Identifiquei uma lacuna em '{main_concept}'. Podemos explorar mais?"
        return None
    
    def passive_knowledge_analysis(self):
        """Analisa passivamente o conhecimento em busca de lacunas"""
        current_time = time.time()
        
        # Analisar apenas uma vez por hora
        if current_time - self.last_analysis < 3600:
            return
            
        self.last_analysis = current_time
        
        print("🧠 Realizando análise passiva do conhecimento...")
        logging.info("Realizando análise passiva do conhecimento")
        
        # Analisar conceitos com baixa validação
        for concept in list(self.memory.knowledge_graph.keys())[:50]:  # Limitar para performance
            # Verificar validação cruzada
            validation_status = self.memory.validator.cross_validate(concept, self.memory)["status"]
            if validation_status != "validado":
                self.knowledge_gaps[concept] = self.knowledge_gaps.get(concept, 0) + 1
                logging.info(f"Lacuna detectada: {concept} (validação: {validation_status})")
                print(f"🔍 Lacuna detectada: {concept} (validação: {validation_status})")
        
        # Atualizar clusters de conhecimento (uma vez por dia)
        if current_time - self.last_clustering > 86400:
            self.update_knowledge_clusters()
            self.last_clustering = current_time
    
    def update_knowledge_clusters(self):
        """Atualiza clusters de conhecimento usando UMAP e K-Means"""
        if len(self.memory.knowledge_graph) < 10:
            return
            
        concepts = list(self.memory.knowledge_graph.keys())
        embeddings = []
        
        # Coletar embeddings para os conceitos
        for concept in concepts:
            embedding = self.memory.get_cached_embedding(concept)
            embeddings.append(embedding)
        
        # Reduzir dimensionalidade com UMAP
        reducer = umap.UMAP(n_components=5, random_state=42)
        reduced_embeddings = reducer.fit_transform(embeddings)
        
        # Clusterizar com K-Means
        n_clusters = min(10, len(concepts) // 5)
        if n_clusters < 2:
            return
            
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(reduced_embeddings)
        
        # Atualizar clusters
        self.clusters = {}
        for i, concept in enumerate(concepts):
            cluster_id = clusters[i]
            self.clusters.setdefault(cluster_id, []).append(concept)
        
        logging.info(f"Atualizados clusters de conhecimento: {n_clusters} clusters")
        print(f"🧠 Atualizados clusters de conhecimento: {n_clusters} clusters")
    
    def generate_causal_hypothesis(self, concept):
        """Gera hipóteses causais usando dados reais da memória"""
        if concept not in self.memory.knowledge_graph or len(self.memory.knowledge_graph[concept]) < 2:
            return None
            
        try:
            related_concepts = self.memory.knowledge_graph[concept][:2]
            
            # Construir prompt para geração de hipótese
            prompt = (
                "Como cientista, gere uma hipótese causal plausível relacionando os conceitos abaixo, "
                "baseando-se em conhecimento científico estabelecido. Seja conciso e claro.\n\n"
                f"Conceito Principal: {concept}\n"
                f"Conceitos Relacionados: {', '.join(related_concepts)}\n\n"
                "Hipótese:"
            )
            
            # Gerar hipótese usando o modelo
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            outputs = model.generate(
                inputs.input_ids,
                max_new_tokens=150,
                num_beams=3,
                early_stopping=True
            )
            hypothesis = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extrair apenas a hipótese (remover o prompt)
            if "Hipótese:" in hypothesis:
                hypothesis = hypothesis.split("Hipótese:", 1)[1].strip()
            
            self.hypotheses.append(hypothesis)
            self.memory.add(f"Hipótese causal: {hypothesis}", source="geração_causal", importance=0.95)
            
            return hypothesis
        except Exception as e:
            logging.error(f"Erro na geração de hipótese causal: {str(e)}")
            print(f"⚠️ Erro na geração de hipótese causal: {str(e)}")
            return None
    
    def generate_creative_question(self):
        """Gera perguntas criativas usando abordagem neuro-simbólica"""
        if not self.memory.knowledge_graph:
            return None
        
        # Usar clusters para gerar perguntas interdisciplinares
        if self.clusters:
            cluster_ids = list(self.clusters.keys())
            if len(cluster_ids) > 1:
                cluster1 = np.random.choice(cluster_ids)
                cluster2 = np.random.choice([c for c in cluster_ids if c != cluster1])
                
                concept1 = np.random.choice(self.clusters[cluster1])
                concept2 = np.random.choice(self.clusters[cluster2])
                
                question = f"Como {concept1} do grupo {cluster1} se relaciona com {concept2} do grupo {cluster2} em um contexto interdisciplinar?"
                self.memory.add(f"Pergunta criativa: {question}", source="curiosidade", importance=0.85)
                return question
        
        # Selecionar conceito aleatório
        concept = np.random.choice(list(self.memory.knowledge_graph.keys()))
        related = self.memory.knowledge_graph[concept][:2] if concept in self.memory.knowledge_graph and len(self.memory.knowledge_graph[concept]) >= 2 else ["X", "Y"]
        
        templates = [
            f"Que implicações éticas podem surgir do avanço em {concept}?",
            f"Se {concept} fosse fundamental para uma nova tecnologia, como ela transformaria a sociedade?",
            f"Que analogias criativas poderiam explicar {concept} para um público leigo?"
        ]
        
        question = np.random.choice(templates)
        self.memory.add(f"Pergunta criativa: {question}", source="curiosidade", importance=0.85)
        return question
    
    def explore_interests(self):
        """Explora interesses próprios com base em lacunas de conhecimento"""
        if not self.knowledge_gaps:
            return self.generate_creative_question()
            
        # Selecionar lacuna mais significativa
        concept = max(self.knowledge_gaps, key=self.knowledge_gaps.get)
        
        # Gerar hipótese causal ou pergunta criativa
        if np.random.rand() > 0.5:
            return self.generate_causal_hypothesis(concept)
        return self.generate_creative_question()
    
    def generate_research_question(self, memory):
        """Gera perguntas para pesquisa científica"""
        self.interaction_count += 1
        
        if self.knowledge_gaps:
            concept = max(self.knowledge_gaps, key=self.knowledge_gaps.get)
            template = np.random.choice(self.question_templates)
            
            if '{concept2}' in template and len(memory.knowledge_graph) > 1:
                # Encontrar conceito relacionado do mesmo cluster
                if self.clusters:
                    for cluster_id, concepts in self.clusters.items():
                        if concept in concepts:
                            related = [c for c in concepts if c != concept]
                            if related:
                                concept2 = np.random.choice(related)
                                return template.format(concept=concept, concept2=concept2)
                
                # Fallback: qualquer conceito relacionado
                related_concepts = [c for c in memory.knowledge_graph if c != concept]
                if related_concepts:
                    concept2 = np.random.choice(related_concepts)
                    return template.format(concept=concept, concept2=concept2)
            
            return template.format(concept=concept)
        
        elif self.interaction_count % 5 == 0 and memory.knowledge_graph:
            concept = np.random.choice(list(memory.knowledge_graph.keys()))
            return f"🤔 Que novas descobertas poderíamos fazer sobre '{concept}'?"
        
        return None

# ================================================================
# SISTEMA DE APRENDIZADO AUTÔNOMO (MODO SONO)
# ================================================================
class AutonomousLearningSystem:
    def __init__(self, memory, curiosity):
        self.memory = memory
        self.curiosity = curiosity
        self.learning_active = False
        self.sleep_interval = 1800  # 30 minutos entre ciclos de aprendizado
        self.learning_thread = None
        self.stop_event = threading.Event()

    def start_learning_sleep(self):
        """Ativa o modo de sono de aprendizado contínuo"""
        if self.learning_active:
            print("⚠️ Modo de aprendizado já está ativo")
            return
            
        self.learning_active = True
        self.stop_event.clear()
        print("\n💤 Entrando em modo de sono de aprendizado...")
        print(f"🔁 Ciclos de aprendizado a cada {self.sleep_interval//60} minutos")
        print("Digite 'acordar' para retornar ao modo interativo\n")
        logging.info("Ativando modo sono de aprendizado")
        
        self.learning_thread = threading.Thread(target=self.learning_loop)
        self.learning_thread.daemon = True
        self.learning_thread.start()

    def stop_learning_sleep(self):
        """Desativa o modo de sono de aprendizado"""
        if not self.learning_active:
            return
            
        self.learning_active = False
        self.stop_event.set()
        if self.learning_thread and self.learning_thread.is_alive():
            self.learning_thread.join(timeout=5)
        print("\n🧠 Retornando ao modo interativo")
        logging.info("Desativando modo sono de aprendizado")

    def learning_loop(self):
        """Loop principal de aprendizado autônomo"""
        cycle_count = 0
        
        while not self.stop_event.is_set():
            cycle_count += 1
            print(f"\n🔁 CICLO DE APRENDIZADO AUTÔNOMO #{cycle_count}")
            logging.info(f"Iniciando ciclo de aprendizado autônomo #{cycle_count}")
            
            try:
                # 1. Análise passiva do conhecimento
                self.curiosity.passive_knowledge_analysis()
                
                # 2. Exploração de interesses científicos
                if exploration := self.curiosity.explore_interests():
                    print(f"\n🧠 Exploração Autônoma: {exploration}")
                    logging.info(f"Exploração autônoma: {exploration}")
                    
                    # Tentar responder a própria pergunta
                    context_items = self.memory.retrieve(exploration, k=3)
                    context = " | ".join([corrected for _, _, corrected in context_items])
                    
                    if context:
                        print("\n🔍 Investigando resposta...")
                        analysis = scientific_reasoning(exploration, context)
                        print(f"\n💡 Insight: {analysis[:300]}")
                        self.memory.add(f"Auto-investigação: {exploration}", source="curiosidade", importance=0.8)
                        self.memory.add(f"Auto-resposta: {analysis}", source="curiosidade", importance=0.85)
                
                # 3. Aprendizado de novos artigos científicos
                self.learn_from_scientific_sources()
                
                # 4. Consolidação periódica
                if cycle_count % 3 == 0:
                    self.memory.consolidate_knowledge()
                    self.memory.save_state(MEMORY_FILE)
                
            except Exception as e:
                logging.error(f"Erro durante ciclo de aprendizado: {str(e)}")
                print(f"⚠️ Erro durante ciclo de aprendizado: {str(e)}")
            
            # 5. Espera até o próximo ciclo
            for _ in range(self.sleep_interval):
                if self.stop_event.is_set():
                    return
                time.sleep(1)

    def learn_from_scientific_sources(self):
        """Busca e aprende com novas fontes científicas"""
        print("\n🔍 Buscando novos conhecimentos científicos...")
        logging.info("Buscando novos conhecimentos científicos")
        
        # Selecionar tópico com lacuna de conhecimento
        if not self.curiosity.knowledge_gaps:
            return
            
        concept = max(self.curiosity.knowledge_gaps, key=self.curiosity.knowledge_gaps.get)
        
        # Buscar na Wikipedia
        wiki_result = self.memory.validator.validate_wikipedia(concept, self.memory)
        if wiki_result:
            print(f"📚 Aprendizado da Wikipedia: {wiki_result['text'][:100]}...")
            self.memory.add(
                f"Conceito: {concept} | Wikipedia: {wiki_result['text'][:300]}", 
                source=wiki_result['source'], 
                importance=0.85
            )
        
        # Buscar no arXiv
        arxiv_results = self.memory.validator.validate_arxiv(concept)
        if arxiv_results:
            for result in arxiv_results:
                print(f"📄 Artigo científico: {result['text'][:100]}...")
                self.memory.add(
                    f"Conceito: {concept} | arXiv: {result['text'][:300]}", 
                    source=result['source'], 
                    importance=0.9
                )
        
        # Buscar em fontes acadêmicas
        web_result = self.memory.validator.validate_web(concept)
        if web_result:
            print(f"🌐 Conhecimento acadêmico: {web_result['text'][:100]}...")
            self.memory.add(
                f"Conceito: {concept} | {web_result['source']}: {web_result['text'][:300]}", 
                source=web_result['source'], 
                importance=0.8
            )

    def status(self):
        """Retorna o status do sistema de aprendizado"""
        return {
            "active": self.learning_active,
            "sleep_interval": self.sleep_interval,
            "cycle_count": self.learning_thread.native_id if self.learning_thread else 0
        }

# ================================================================
# MEMÓRIA CIENTÍFICA COM FAISS E SEGURANÇA (CORRIGIDA)
# ================================================================
class ScientificMemory:
    def __init__(self, dim=768, max_size=1500):
        self.memory = []
        self.temporal_buffer = deque(maxlen=100)
        self.knowledge_graph = {}
        self.max_size = max_size
        self.access_count = {}
        self.importance_decay = 0.98
        self.correction_map = {}
        self.correction_count = 0
        self.usage_impact = {}
        self.knowledge_base = []
        self.validator = KnowledgeValidator()
        self.last_consolidation = time.time()
        
        # Inicializar índice FAISS
        self.index = faiss.IndexFlatL2(dim)
        self.index_id_map = {}
        self.id_to_item = {}
        
        # Carregar conhecimento básico
        self.load_foundational_knowledge()

    def load_foundational_knowledge(self):
        """Carrega conhecimento fundamental inicial"""
        foundations = [
            "Matemática é a ciência do estudo de quantidades, estruturas, espaço e mudança.",
            "Física é a ciência que estuda a natureza e seus fenômenos em seus aspectos mais gerais.",
            "Química é a ciência que estuda a composição, estrutura e propriedades da matéria.",
            "Biologia é a ciência que estuda a vida e os organismos vivos."
        ]
        
        for fact in foundations:
            # Não validar durante o carregamento inicial
            self.add(fact, source="conhecimento_fundamental", importance=1.3, validate=False)

    def _store_item(self, text, source, importance, embedding):
        """Armazena item na memória com FAISS - VERSÃO CORRIGIDA"""
        # Ajustar dimensionalidade do embedding se necessário
        if embedding.ndim == 1:
            embedding = np.expand_dims(embedding, 0)
        elif embedding.ndim > 2:
            embedding = embedding.squeeze(0)
            
        item_id = hashlib.md5(text.encode('utf-8')).hexdigest()  # ID estável: hash do texto completo (o hash() nativo muda a cada processo e text[:50] fazia textos com o mesmo início colidirem)
        
        memory_item = {
            "text": text,
            "source": source,
            "timestamp": time.time(),
            "importance": importance,
            "embedding": embedding,
            "last_access": time.time(),
            "id": item_id
        }
        
        # Adicionar ao FAISS
        self.index.add(embedding.astype('float32'))
        idx = self.index.ntotal - 1  # O índice do último item adicionado
        self.index_id_map[idx] = item_id
        self.id_to_item[item_id] = memory_item

        # Manter lista sequencial para backup
        self.memory.append(memory_item)
        self.temporal_buffer.append(text)
        
        # Atualizar grafo de conhecimento
        keywords = self.extract_scientific_keywords(text)
        for kw in keywords:
            self.knowledge_graph.setdefault(kw, []).append(text)
        
        self.access_count[text] = self.access_count.get(text, 0) + 1
        print(f"📚 Conhecimento armazenado: {text[:50]}...")
        logging.info(f"Conhecimento armazenado: {text[:50]}...")

    def add(self, text, source="user", importance=1.0, validate=True):
        """Adiciona conhecimento com priorização científica e controle de validação"""
        if not text or text.strip() == "":
            return
            
        # Verificar capacidade e consolidar se necessário
        if len(self.memory) >= self.max_size:
            self.consolidate_knowledge()
        
        # Se for uma correção, processar de forma especial
        if source == "correção":
            self.process_correction(text)
            return
        
        # Validação automática para conceitos-chave (controlada por parâmetro)
        if validate and importance > 0.8 and len(text) > 20:
            concepts = self.extract_scientific_keywords(text)
            for concept in concepts[:2]:  # Validar até 2 conceitos principais
                # Evitar validação de textos de validação
                if not text.startswith("Validação"):
                    self.validator.cross_validate(concept, self)
        
        # Iniciar animação para geração de embedding
        stop_event = threading.Event()
        anim_thread = threading.Thread(target=animate_thinking, args=(stop_event, "Armazenando conhecimento..."))
        anim_thread.start()
        
        try:
            # Gerar ou recuperar embedding
            embedding = self.get_cached_embedding(text)
            self._store_item(text, source, importance, embedding)
        finally:
            stop_event.set()
            anim_thread.join()

    def process_correction(self, correction_text):
        """Processa uma correção ao conhecimento existente"""
        parts = correction_text.split(" é ", 1)
        if len(parts) < 2:
            print("⚠️ Formato de correção inválido. Use: 'conceito é correção'")
            return
            
        concept, correction = parts[0].strip(), parts[1].strip()
        
        # Registrar correção
        self.correction_map[concept.lower()] = correction
        self.correction_count += 1
        
        # Atualizar itens de memória relacionados
        updated_count = 0
        for item in self.memory:
            if concept.lower() in item['text'].lower():
                # Substituir o conceito incorreto pela correção
                new_text = re.sub(rf'\b{re.escape(concept)}\b', correction, item['text'], flags=re.IGNORECASE)
                if new_text != item['text']:
                    item['text'] = new_text
                    item['importance'] *= 1.2  # Aumentar importância
                    updated_count += 1
                    
        print(f"✅ Aplicada(s) {updated_count} correção(ões) para '{concept}'")
        logging.info(f"Aplicada(s) {updated_count} correção(ões) para '{concept}'")
        
        # Adicionar correção como novo conhecimento
        embedding = self.get_cached_embedding(f"{concept} é {correction}")
        self._store_item(f"{concept} é {correction}", "correção", 1.5, embedding)

    def retrieve(self, query, k=4):
        """Recupera conhecimento com FAISS e reranking"""
        if not self.memory:
            return []
        
        # Aplicar correções à consulta
        for concept, correction in self.correction_map.items():
            if concept in query.lower():
                query = query.replace(concept, correction)
        
        # Iniciar animação para processamento
        stop_event = threading.Event()
        anim_thread = threading.Thread(target=animate_thinking, args=(stop_event, "Recuperando conhecimento..."))
        anim_thread.start()
        
        try:    
            # Obter embedding da consulta
            query_embed = self.get_cached_embedding(query).astype('float32')
            
            # Busca FAISS (top 2*k)
            _, I = self.index.search(np.expand_dims(query_embed, 0), k*2)
            
            # Coletar candidatos
            candidates = []
            for idx in I[0]:
                if idx in self.index_id_map:
                    item_id = self.index_id_map[idx]
                    item = self.id_to_item.get(item_id)
                    if item:
                        candidates.append(item)
            
            # Calcular pontuação para cada candidato (PESOS CORRIGIDOS)
            results = []
            current_time = time.time()
            for item in candidates:
                # Aplicar correções ao texto armazenado
                corrected_text = item['text']
                for concept, correction in self.correction_map.items():
                    if concept in corrected_text.lower():
                        corrected_text = re.sub(rf'\b{re.escape(concept)}\b', correction, corrected_text, flags=re.IGNORECASE)
                
                # Calcular similaridade com texto corrigido
                query_flat = query_embed.flatten()
                item_flat = item["embedding"].flatten()
                
                # Prevenir overflow com normalização segura
                norm_query = np.linalg.norm(query_flat) + 1e-9
                norm_item = np.linalg.norm(item_flat) + 1e-9
                
                # Calcular similaridade de cosseno
                dot_product = np.dot(query_flat, item_flat)
                similarity = dot_product / (norm_query * norm_item)
                similarity = max(-1.0, min(similarity, 1.0))
                
                # Recência
                recency = max(0, 1.0 - (current_time - item["timestamp"]) / (24 * 3600))
                recency = 1.0 if item["text"] in self.temporal_buffer else recency
                
                # Frequência de acesso
                access_count = self.access_count.get(item["text"], 0)
                access_score = 1 / (1 + math.exp(-access_count / 5)) if access_count > 0 else 0
                
                # Pontuação combinada (PESOS CORRIGIDOS PARA SOMAR 1.0)
                score = (0.4 * similarity + 
                         0.3 * recency + 
                         0.2 * access_score + 
                         0.1 * item["importance"])
                
                results.append((item, score, corrected_text))
                item["last_access"] = current_time
            
            # Ordenar e retornar os k mais relevantes
            sorted_results = sorted(results, key=lambda x: x[1], reverse=True)[:k]
            return [(item, score, corrected) for item, score, corrected in sorted_results]
        
        finally:
            stop_event.set()
            anim_thread.join()

    def consolidate_knowledge(self, focus_low_scores=False):
        """Consolida conhecimento, removendo itens menos relevantes"""
        current_time = time.time()
        
        # Consolidar no máximo uma vez por minuto
        if current_time - self.last_consolidation < 60:
            return
            
        self.last_consolidation = current_time
        
        print("🧠 Realizando consolidação de conhecimento...")
        logging.info("Realizando consolidação de conhecimento")
        
        for item in self.memory:
            # Aplicar decaimento de importância
            item["importance"] *= self.importance_decay
            
            # Decaimento adicional apenas para itens menos importantes
            if current_time - item["last_access"] > 7 * 24 * 3600 and item["importance"] < 1.0:
                item["importance"] *= 0.9
                
            # Reforçar conhecimento útil
            item_id = item["id"]
            if item_id in self.usage_impact:
                usage_data = self.usage_impact[item_id]
                if usage_data["count"] > 0:
                    usefulness_avg = usage_data["total_usefulness"] / usage_data["count"]
                    item["importance"] *= max(1.0, usefulness_avg * 1.3)
        
        # Ordenar por importância e acesso
        if focus_low_scores:
            # Priorizar itens com baixo impacto de uso
            self.memory.sort(key=lambda x: (
                x["importance"] * 
                (1 - (self.usage_impact.get(x["id"], {"total_usefulness": 0})["total_usefulness"] / 10))
            ))
        else:
            self.memory.sort(key=lambda x: (x["importance"] * self.access_count.get(x["text"], 0) / 
                                          (1 + (current_time - x["timestamp"]) / (24 * 3600))), reverse=True)

        # Manter apenas os mais relevantes
        retain_count = int(self.max_size * 0.85)
        self.memory = self.memory[:retain_count]
        
        # Reconstruir índice FAISS
        self._rebuild_faiss_index()
        
        # Liberar memória
        gc.collect()
        
        print(f"🧠 Conhecimento consolidado! Itens: {len(self.memory)}/{self.max_size}")
        logging.info(f"Conhecimento consolidado. Itens: {len(self.memory)}/{self.max_size}")

    def _rebuild_faiss_index(self):
        """Reconstroi o índice FAISS após consolidação - VERSÃO CORRIGIDA"""
        self.index.reset()
        self.index_id_map = {}
        self.id_to_item = {}
        
        # Coletar todos os embeddings em uma matriz
        embeddings = []
        for item in self.memory:
            emb = item["embedding"]
            # Garantir que o embedding seja 2D
            if emb.ndim == 1:
                emb = np.expand_dims(emb, 0)
            embeddings.append(emb)
        
        if embeddings:
            embeddings = np.vstack(embeddings).astype('float32')
            self.index.add(embeddings)
            
            # Reconstruir mapeamento
            for idx, item in enumerate(self.memory):
                self.index_id_map[idx] = item["id"]
                self.id_to_item[item["id"]] = item

    def extract_scientific_keywords(self, text, top_n=5):
        """Extrai palavras-chave científicas"""
        words = re.findall(r'\b\w{4,}\b', text.lower())
        if not words:
            return []
            
        word_scores = {}
        text_embed = self.get_cached_embedding(text).flatten()
        for word in set(words):
            word_embed = self.get_cached_embedding(word).flatten()
            norm_word = np.linalg.norm(word_embed) + 1e-9
            norm_text = np.linalg.norm(text_embed) + 1e-9
            dot_product = np.dot(word_embed, text_embed)
            similarity = dot_product / (norm_word * norm_text)
            word_scores[word] = max(-1.0, min(similarity, 1.0))
        
        return sorted(word_scores, key=word_scores.get, reverse=True)[:top_n]

    @lru_cache(maxsize=10000)
    def get_cached_embedding(self, text):
        """Obtém embedding do cache ou gera novo - com cache LRU"""
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        
        # Obter embeddings da penúltima camada
        last_hidden_states = outputs.hidden_states[-2]  # Penúltima camada
        embedding = last_hidden_states.mean(dim=1).squeeze(0).numpy()  # Remover dimensão extra
        
        return embedding
    
    def record_usage_impact(self, item_id, usefulness):
        """Registras utilidade do conhecimento em respostas"""
        if item_id not in self.usage_impact:
            self.usage_impact[item_id] = {
                'count': 0,
                'total_usefulness': 0
            }
        self.usage_impact[item_id]['count'] += 1
        self.usage_impact[item_id]['total_usefulness'] += usefulness
    
    def add_knowledge_reference(self, fact):
        """Adiciona fatos verificados como base para avaliação"""
        if fact not in self.knowledge_base:
            self.knowledge_base.append(fact)
            print(f"📝 Adicionado fato verificável: {fact[:60]}...")
            logging.info(f"Adicionado fato verificável: {fact[:60]}...")
    
    def visualize_knowledge_graph(self, top_concepts=15):
        """Visualiza o grafo de conhecimento como hierarquia de conceitos.

        A estrutura desenhada vem SOMENTE dos dados que a memória guarda:
        - ARESTAS DE RELAÇÃO: dois conceitos se ligam quando foram
          extraídos do MESMO fato armazenado (co-ocorrência real na
          base; a espessura cresce com o número de fatos em comum).
        - HIERARQUIA: os fatos fundacionais (fonte
          "conhecimento_fundamental") viram as raízes — o nome da área
          é a primeira palavra do fato. Cada conceito entra na área do
          fato fundacional em que aparece; conceito que só aparece em
          fatos novos entra na área com a qual mais compartilha fatos;
          quem não compartilha com nenhuma fica no grupo "outros
          conceitos", sem relação inventada.
        """
        if not self.knowledge_graph:
            print("⚠️ Grafo de conhecimento vazio")
            return

        try:
            import itertools

            # texto -> conceitos extraídos dele (inversão do knowledge_graph)
            texto_conceitos = {}
            for conceito, textos in self.knowledge_graph.items():
                for t in textos:
                    texto_conceitos.setdefault(t, []).append(conceito)

            # raízes: fatos fundacionais; nome da área = 1ª palavra do fato
            raizes = {}
            for item in self.memory:
                if item.get("source") == "conhecimento_fundamental":
                    rotulo = item["text"].split()[0].strip(".,").capitalize()
                    raizes[rotulo] = set(texto_conceitos.get(item["text"], []))

            def area_do(conceito):
                for rotulo, conceitos in raizes.items():
                    if conceito in conceitos:
                        return rotulo
                textos = set(self.knowledge_graph.get(conceito, []))
                melhor, melhor_score = "Outros conceitos", 0
                for rotulo, conceitos in raizes.items():
                    score = sum(1 for t in textos
                                if set(texto_conceitos.get(t, [])) & conceitos)
                    if score > melhor_score:
                        melhor, melhor_score = rotulo, score
                return melhor

            # arestas de relação por co-ocorrência no mesmo fato
            pesos = {}
            for t, conceitos in texto_conceitos.items():
                for a, b in itertools.combinations(sorted(set(conceitos)), 2):
                    pesos[(a, b)] = pesos.get((a, b), 0) + 1

            # conceitos principais por grau (nº de relações ponderado)
            grau = {}
            for (a, b), w in pesos.items():
                grau[a] = grau.get(a, 0) + w
                grau[b] = grau.get(b, 0) + w
            nomes_raiz = {r.lower() for r in raizes}
            # a espinha da hierarquia entra inteira: todos os conceitos dos
            # fatos fundacionais; o restante da cota vai pros mais ligados
            da_base = set()
            for conceitos in raizes.values():
                da_base |= conceitos
            da_base = {c for c in da_base if c.lower() not in nomes_raiz}
            resto = [c for c in sorted(grau, key=grau.get, reverse=True)
                     if c not in da_base and c.lower() not in nomes_raiz]
            principais = sorted(da_base) + resto
            principais = principais[:max(top_concepts, len(da_base))]
            principais.sort(key=lambda c: (area_do(c), -grau.get(c, 0)))

            G = nx.Graph()
            for rotulo in raizes:
                G.add_node(rotulo, subset=0, tipo="raiz")
            for c in principais:
                G.add_node(c, subset=1, tipo="conceito")
            for c in principais:
                area = area_do(c)
                if area in G:
                    G.add_edge(area, c, tipo="hierarquia", weight=1)
            for (a, b), w in pesos.items():
                if a in G and b in G:
                    G.add_edge(a, b, tipo="relacao", weight=w)

            if G.number_of_nodes() == 0:
                print("⚠️ Grafo de conhecimento vazio")
                return

            pos = nx.multipartite_layout(G, subset_key="subset", align="horizontal")
            # multipartite põe o subset 0 embaixo; a árvore se lê com a
            # raiz no topo -> inverte o eixo y
            pos = {n: (x, -y) for n, (x, y) in pos.items()}

            paleta = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]
            cores_area = {}
            for i, rotulo in enumerate(list(raizes) + ["Outros conceitos"]):
                cores_area[rotulo] = paleta[i % len(paleta)]
            node_colors, node_sizes = [], []
            for n in G.nodes:
                if G.nodes[n].get("tipo") == "raiz":
                    node_colors.append(cores_area[n])
                    node_sizes.append(2800)
                else:
                    node_colors.append(cores_area[area_do(n)])
                    node_sizes.append(1500)

            plt.figure(figsize=(14, 9))
            arestas_h = [(u, v) for u, v, d in G.edges(data=True) if d.get("tipo") == "hierarquia"]
            arestas_r = [(u, v) for u, v, d in G.edges(data=True) if d.get("tipo") == "relacao"]
            nx.draw_networkx_edges(G, pos, edgelist=arestas_h, edge_color="#BBBBBB", width=1.0, style="dashed")
            larguras = [float(G[u][v].get("weight", 1)) for u, v in arestas_r]
            nx.draw_networkx_edges(G, pos, edgelist=arestas_r, edge_color="#666666", width=larguras, alpha=0.85)
            nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes)
            nx.draw_networkx_labels(G, pos, font_size=9.5, font_weight="bold")
            plt.title("Grafo de Conhecimento Científico — áreas, conceitos e relações")
            plt.tight_layout()

            # Salvar imagem
            graph_path = os.path.join(LOG_DIR, "knowledge_graph.png")
            plt.savefig(graph_path)
            plt.close()

            print(f"📊 Grafo de conhecimento salvo em {graph_path}")
            logging.info(f"Grafo de conhecimento salvo em {graph_path}")
            return graph_path
        except Exception as e:
            logging.error(f"Erro ao visualizar grafo: {str(e)}")
            print(f"⚠️ Erro ao visualizar grafo: {str(e)}")
            return None

    def save_state(self, file_path):
        """Salva estado em formato seguro com joblib"""
        try:
            state = {
                "memory": self.memory,
                "knowledge_graph": self.knowledge_graph,
                "access_count": self.access_count,
                "correction_map": self.correction_map,
                "correction_count": self.correction_count,
                "usage_impact": self.usage_impact,
                "knowledge_base": self.knowledge_base
            }
            dump(state, file_path)
            print(f"💾 Estado científico salvo em {file_path}")
            logging.info(f"Estado científico salvo em {file_path}")
        except Exception as e:
            logging.error(f"Erro ao salvar estado: {str(e)}")
            print(f"⚠️ Erro ao salvar estado: {str(e)}")
    
    def load_state(self, file_path):
        """Carrega estado de arquivo seguro"""
        try:
            if os.path.exists(file_path):
                state = load(file_path)
                self.memory = state.get("memory", [])
                self.knowledge_graph = state.get("knowledge_graph", {})
                self.access_count = state.get("access_count", {})
                self.correction_map = state.get("correction_map", {})
                self.correction_count = state.get("correction_count", 0)
                self.usage_impact = state.get("usage_impact", {})
                self.knowledge_base = state.get("knowledge_base", [])
                
                # Reconstruir índice FAISS
                self._rebuild_faiss_index()
                
                print("🔍 Estado científico carregado com sucesso!")
                logging.info("Estado científico carregado com sucesso")
                return True
        except Exception as e:
            logging.error(f"Erro ao carregar estado: {str(e)}")
            print(f"⚠️ Erro ao carregar estado: {str(e)}")
        return False

# ================================================================
# AVALIADOR DE APRENDIZADO BASEADO EM FATOS
# ================================================================
class LearningEvaluator:
    def __init__(self):
        self.assessment_history = []
        self.last_assessment = None
        self.learning_goals = {
            "conceitos_dominados": 50,
            "taxa_precisao": 85.0,
            "respostas_corrigidas": 10
        }
        self.current_performance = {
            "conceitos_dominados": 0,
            "taxa_precisao": 0.0,
            "respostas_corrigidas": 0
        }
    
    def calculate_improvement(self):
        """Calcula taxa de melhoria mensal"""
        if len(self.assessment_history) < 2:
            return 0.0
        
        last_two = self.assessment_history[-2:]
        improvement = 0
        for metric in ["conceitos_dominados", "taxa_precisao"]:
            current = last_two[1].get(metric, 0)
            previous = last_two[0].get(metric, 0)
            if previous > 0:
                improvement += (current - previous) / previous * 100
        return improvement / 2
    
    def assess_understanding(self, memory, concept):
        """Avalia compreensão baseada em fatos verificados"""
        # Buscar fatos verificados sobre o conceito
        verified_facts = [f for f in memory.knowledge_base if concept.lower() in f.lower()]
        
        if not verified_facts:
            return 5.0  # Pontuação neutra se não houver fatos
        
        # Gerar explicação do modelo
        explanation = self._generate_explanation(concept)
        explanation_embed = memory.get_cached_embedding(explanation)
        
        # Calcular similaridade com fatos
        similarities = []
        for fact in verified_facts:
            fact_embed = memory.get_cached_embedding(fact)
            similarity = cosine_similarity(
                explanation_embed.reshape(1, -1), 
                fact_embed.reshape(1, -1)
            )[0][0]
            similarities.append(similarity)
        
        # Normalizar para escala 0-10
        precision_score = np.mean(similarities) * 10 if similarities else 5.0
        return min(10.0, max(0.0, precision_score))

    def _generate_explanation(self, concept):
        """Gera explicação sobre o conceito usando o modelo"""
        prompt = (
            "Como especialista científico, explique de forma clara e precisa:\n\n"
            f"Conceito: {concept}\n"
            "Explicação:"
        )
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            num_beams=2,
            early_stopping=True
        )
        
        explanation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extrair apenas a explicação
        if "Explicação:" in explanation:
            explanation = explanation.split("Explicação:", 1)[1].strip()
        return explanation
    
    def monthly_self_assessment(self, memory):
        """Executa avaliação abrangente do conhecimento"""
        print("\n🔍 INICIANDO AUTOAVALIAÇÃO CIENTÍFICA")
        logging.info("Iniciando autoavaliação científica")
        
        # Selecionar tópicos para avaliação
        topics = list(memory.knowledge_graph.keys())
        if len(topics) > 10:
            topics = topics[:10]  # Limitar a 10 tópicos
            
        scores = []
        
        for topic in topics:
            score = self.assess_understanding(memory, topic)
            scores.append(score)
            print(f"- {topic}: {score:.1f}/10")
            logging.info(f"Avaliação: {topic} - {score:.1f}/10")
        
        # Calcular métricas
        avg_score = sum(scores) / len(scores)
        concepts_covered = len(topics)
        precision_rate = avg_score * 10
        
        # Atualizar histórico
        assessment = {
            "date": datetime.now().isoformat(),
            "avg_score": avg_score,
            "concepts_covered": concepts_covered,
            "precision_rate": precision_rate,
            "corrections": memory.correction_count
        }
        
        self.assessment_history.append(assessment)
        self.last_assessment = datetime.now()
        
        # Atualizar desempenho atual
        self.current_performance = {
            "conceitos_dominados": concepts_covered,
            "taxa_precisao": precision_rate,
            "respostas_corrigidas": memory.correction_count
        }
        
        print(f"\n📊 DESEMPENHO GERAL: {avg_score:.1f}/10")
        print(f"📚 Conceitos avaliados: {concepts_covered}")
        logging.info(f"Desempenho geral: {avg_score:.1f}/10")
        
        # Verificar metas
        self.check_learning_goals()
        
        # Salvar estado da avaliação
        self.save_assessment_state()
        
        # Ajustar estratégia de aprendizado
        if avg_score < 6.0:
            print("⚠️ NECESSIDADE DE REFORÇO EM CONCEITOS BÁSICOS")
            logging.warning("Necessidade de reforço em conceitos básicos")
            memory.consolidate_knowledge(focus_low_scores=True)
    
    def check_learning_goals(self):
        """Verifica progresso em relação às metas de aprendizado"""
        print("\n🎯 METAS DE APRENDIZADO:")
        for metric, goal in self.learning_goals.items():
            current = self.current_performance.get(metric, 0)
            progress = min(100.0, current / goal * 100) if goal > 0 else 0
            print(f"- {metric.replace('_', ' ').title()}: {current}/{goal} ({progress:.1f}%)")
            logging.info(f"Meta de aprendizado: {metric} - {current}/{goal} ({progress:.1f}%)")
            
            # Ajustar metas se necessário
            if progress > 90:
                self.learning_goals[metric] = int(goal * 1.3)
    
    def show_learning_dashboard(self):
        """Exibe dashboard visual de progresso"""
        if not self.assessment_history:
            print("\n📊 Dados de avaliação ainda não disponíveis")
            return
            
        # Calcular métricas
        improvement_rate = self.calculate_improvement()
        latest = self.assessment_history[-1]
        knowledge_coverage = latest["concepts_covered"] / 100  # % de cobertura
        
        print(f"\n📈 DASHBOARD DE APRENDIZADO")
        print(f"- Taxa de Melhoria: {improvement_rate:.1f}%/mês")
        print(f"- Conceitos Dominados: {knowledge_coverage:.1%}")
        print(f"- Respostas Autocorrigidas: {latest['corrections']}")
        
        # Exibir gráfico simples
        print("\nEVOLUÇÃO DE DESEMPENHO:")
        for assessment in self.assessment_history[-5:]:
            score = assessment["avg_score"]
            bar = '█' * int(score)
            date = datetime.fromisoformat(assessment["date"]).strftime('%d/%m')
            print(f"{date}: {bar} {score:.1f}/10")
    
    def save_assessment_state(self):
        """Salva o estado da avaliação de aprendizado em JSON"""
        try:
            state = {
                "assessment_history": self.assessment_history,
                "learning_goals": self.learning_goals,
                "current_performance": self.current_performance,
                "last_assessment": self.last_assessment.isoformat() if self.last_assessment else None
            }
            with open(ASSESSMENT_FILE, "w") as f:
                json.dump(state, f, indent=2, default=self._handle_float32)
            logging.info("Estado da avaliação salvo com sucesso")
        except Exception as e:
            logging.error(f"Erro ao salvar avaliação: {str(e)}")
            print(f"⚠️ Erro ao salvar avaliação: {str(e)}")
    
    def _handle_float32(self, obj):
        """Conversor para serialização JSON"""
        if isinstance(obj, np.float32):
            return float(obj)
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")
    
    def load_assessment_state(self):
        """Carrega avaliações anteriores de JSON"""
        try:
            if os.path.exists(ASSESSMENT_FILE):
                with open(ASSESSMENT_FILE, "r") as f:
                    state = json.load(f)
                    self.assessment_history = state.get("assessment_history", [])
                    self.learning_goals = state.get("learning_goals", {})
                    self.current_performance = state.get("current_performance", {})
                    last_assessment = state.get("last_assessment")
                    self.last_assessment = datetime.fromisoformat(last_assessment) if last_assessment else None
                print("📊 Histórico de avaliações carregado")
                logging.info("Histórico de avaliações carregado")
        except json.JSONDecodeError as e:
            logging.error(f"Erro de decodificação JSON: {str(e)}")
            print(f"⚠️ Erro de decodificação JSON: {str(e)}")
        except Exception as e:
            logging.error(f"Erro ao carregar avaliações: {str(e)}")
            print(f"⚠️ Erro ao carregar avaliações: {str(e)}")

# ================================================================
# GERENCIADOR DE RECURSOS COM PREVENÇÃO
# ================================================================
class LabResourceMonitor:
    def __init__(self, max_mem=80):  # Margem de segurança mais conservadora
        self.max_mem = max_mem
        self.start_time = time.time()
        self.interaction_count = 0
    
    def check_lab_resources(self):
        """Monitora os recursos do laboratório computacional com prevenção"""
        mem = psutil.virtual_memory()
        status = {
            "memory_percent": mem.percent,
            "memory_used": f"{mem.used/(1024**3):.1f}GB",
            "memory_total": f"{mem.total/(1024**3):.1f}GB",
            "cpu_percent": psutil.cpu_percent(),
            "interactions": self.interaction_count,
            "uptime": time.time() - self.start_time
        }
        
        # Alertas preventivos
        if mem.percent > self.max_mem - 10:  # 10% abaixo do máximo
            status["alert"] = "⚠️ ALERTA PREVENTIVO: Memória crítica! Consolidando conhecimento..."
        elif mem.percent > self.max_mem:
            status["alert"] = "🚨 ALERTA: Memória crítica! Consolidando conhecimento imediatamente..."
        
        return status
    
    def record_interaction(self):
        self.interaction_count += 1

# ================================================================
# FUNÇÕES CIENTÍFICAS PRINCIPAIS - ATUALIZADAS
# ================================================================
def scientific_reasoning(query, context):
    """Gera resposta com método científico estruturado"""
    # Reduzir e limpar contexto
    context = clean_context(context[:500])
    
    prompt = (
        "Como pesquisador científico, responda de forma precisa, concisa e fundamentada:\n\n"
        f"Contexto relevante: {context}\n\n"
        f"Pergunta: {query}\n"
        "Resposta científica:"
    )
    
    # Iniciar animação para geração de resposta
    stop_event = threading.Event()
    anim_thread = threading.Thread(target=animate_thinking, args=(stop_event, "Analisando cientificamente..."))
    anim_thread.start()
    
    try:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        
        # Gerar resposta com penalidade de repetição
        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens=200,
            num_beams=3,
            early_stopping=True,
            repetition_penalty=2.0,
            no_repeat_ngram_size=4,
            pad_token_id=tokenizer.eos_token_id
        )
        
        full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extrair apenas a parte da resposta
        response_start = full_response.find("Resposta científica:") + len("Resposta científica:")
        response = full_response[response_start:].strip()
        
        # Pós-processamento para remover repetições
        response = remove_repetitions(response)
        
        return response
    
    finally:
        stop_event.set()
        anim_thread.join()

def scientific_reasoning_with_references(query, context, context_items):
    """Gera resposta com referências validadas"""
    response = scientific_reasoning(query, context)
    
    # Coletar fontes
    sources = set()
    for item, _, _ in context_items:
        if "source" in item and item["source"]:
            source = item["source"]
            # Filtrar fontes internas
            if not source.startswith(("diálogo", "análise", "síntese")):
                sources.add(source)
    
    # Adicionar referências
    if sources:
        response += "\n\n📚 Referências Validadas:\n" + "\n".join([f"- {s}" for s in sources])
    
    return response

def generate_summary(topic, context):
    """Gera um resumo conciso sobre um tópico específico"""
    # Prompt otimizado para síntese
    summary_prompt = (
        "RESUMO CIENTÍFICO:\n"
        "Por favor, produza um resumo conciso e focado sobre o tópico abaixo, "
        "usando apenas as informações fornecidas no contexto.\n\n"
        f"Tópico: {topic}\n"
        f"Contexto: {context}\n\n"
        "Resumo:"
    )
    
    inputs = tokenizer(summary_prompt, return_tensors="pt", truncation=True, max_length=512)
    outputs = model.generate(
        **inputs, 
        max_new_tokens=250,
        repetition_penalty=2.0,
        no_repeat_ngram_size=4,
        temperature=0.7
    )
    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extrair apenas o resumo
    if "Resumo:" in summary:
        summary = summary.split("Resumo:", 1)[1].strip()
    
    # Remover qualquer repetição do prompt
    if "RESUMO CIENTÍFICO:" in summary:
        summary = summary.split("RESUMO CIENTÍFICO:", 1)[-1].strip()
    
    # Limitar ao número de sentenças e remover repetições
    summary = remove_repetitions(summary)
    sentences = re.split(r'(?<=[.!?])\s+', summary)
    return ' '.join(sentences[:3])

def clean_context(context):
    """Remove repetições e informações irrelevantes do contexto"""
    # Remover sequências repetidas
    context = re.sub(r'(\b\w+\b)(?:\s+\1)+', r'\1', context)
    
    # Remover metadados de análise
    context = re.sub(r'Análise:\s*', '', context)
    context = re.sub(r'Investigação:\s*', '', context)
    
    # Limitar a 5 sentenças
    sentences = re.split(r'(?<=[.!?])\s+', context)
    return ' '.join(sentences[:5])

def remove_repetitions(text):
    """Remove sequências repetidas no texto"""
    # Remover repetições de frases
    sentences = re.split(r'(?<=[.!?])\s+', text)
    unique_sentences = []
    for sentence in sentences:
        if sentence not in unique_sentences:
            unique_sentences.append(sentence)
    
    # Remover repetições de palavras dentro das sentenças
    cleaned_sentences = []
    for sentence in unique_sentences:
        words = sentence.split()
        unique_words = []
        for word in words:
            if not unique_words or word != unique_words[-1]:
                unique_words.append(word)
        cleaned_sentences.append(' '.join(unique_words))
    
    return ' '.join(cleaned_sentences)

def log_scientific_interaction(user_input, response, context, resources):
    """Registras interações para análise científica"""
    try:
        log_date = datetime.now().strftime("%Y%m%d")
        log_file = os.path.join(LOG_DIR, f"lab_log_{log_date}.md")
        
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"## {datetime.now().strftime('%H:%M:%S')}\n")
            f.write(f"**Investigador**: {user_input}\n\n")
            f.write(f"**Contexto Experimental**: {context[:200]}...\n\n")
            f.write("**Análise Científica**:\n")
            f.write(f"{response}\n\n")
            f.write("**Status do Laboratório**:\n")
            f.write(f"- Memória: {resources['memory_percent']}% ({resources['memory_used']}/{resources['memory_total']})\n")
            f.write(f"- CPU: {resources['cpu_percent']}%\n")
            f.write(f"- Interações: {resources['interactions']}\n")
            f.write(f"- Tempo Operacional: {int(resources['uptime']//3600)}h {int((resources['uptime']%3600)//60)}min\n\n")
            if "alert" in resources:
                f.write(f"**ALERTA**: {resources['alert']}\n\n")
            f.write("---\n\n")
    except Exception as e:
        logging.error(f"Falha no registro científico: {str(e)}")
        print(f"⚠️ Falha no registro científico: {str(e)}")

# ================================================================
# LOOP PRINCIPAL DE PESQUISA ATUALIZADO
# ================================================================
def scientific_research_loop():
    global model, tokenizer
    
    # Configurar ambiente científico
    is_partition_ready = setup_scientific_environment()
    working_dir = IA_PARTITION if is_partition_ready else os.getcwd()
    os.chdir(working_dir)
    
    # Inicializar componentes científicos
    model, tokenizer = load_optimized_model()
    memory = ScientificMemory()
    memory.load_state(MEMORY_FILE)  # Carregar com sistema seguro
    
    lab_monitor = LabResourceMonitor(max_mem=80)
    evaluator = LearningEvaluator()
    evaluator.load_assessment_state()
    curiosity = AutonomousCuriosity(memory)
    autonomous_learner = AutonomousLearningSystem(memory, curiosity)  # Novo componente
    
    # Verificar necessidade de autoavaliação
    if evaluator.last_assessment is None or (datetime.now() - evaluator.last_assessment) > timedelta(days=30):
        print("\n⏰ Realizando avaliação mensal de aprendizado...")
        logging.info("Realizando avaliação mensal de aprendizado")
        evaluator.monthly_self_assessment(memory)
    
    # Interface inicial
    print("\n" + "="*60)
    print("🧪 LABORATÓRIO DE IA CIENTÍFICA - v7.0 (MODO SONO)")
    print("="*60)
    print("Protocolos Disponíveis:")
    print("- ensinar <conhecimento>  : Adicionar novo conhecimento")
    print("- corrigir <conceito> é <correção> : Atualizar conhecimento")
    print("- resumo <tópico>         : Síntese de conhecimento")
    print("- validar <conceito>      : Validar conhecimento com fontes externas")
    print("- carregar_pdf <caminho>  : Adicionar conhecimento de PDF")
    print("- grafo                   : Visualizar grafo de conhecimento")
    print("- recursos                : Monitorar recursos do laboratório")
    print("- consolidar              : Otimizar armazenamento de conhecimento")
    print("- avaliar                 : Executar avaliação de aprendizado")
    print("- progresso               : Exibir dashboard de aprendizado")
    print("- dormir                  : Ativar modo sono de aprendizado contínuo")  # Novo comando
    print("- acordar                 : Desativar modo sono")  # Novo comando
    print("- sair                    : Encerrar com salvamento\n")
    
    # Contador para operações autônomas
    autonomous_counter = 0
    
    while True:
        try:
            # Entrada do pesquisador
            user_input = input("\nPesquisador: ").strip()
            if not user_input:
                continue
                
            lab_monitor.record_interaction()
            resource_status = lab_monitor.check_lab_resources()
            autonomous_counter += 1
            
            # Comandos especiais do laboratório
            if user_input.lower() == "sair":
                memory.save_state(MEMORY_FILE)  # Salvar com sistema seguro
                evaluator.save_assessment_state()
                autonomous_learner.stop_learning_sleep()  # Garantir que o modo sono seja desativado
                print("\n🧪 Laboratório encerrado. Conhecimento preservado.")
                logging.info("Laboratório encerrado")
                break
                
            # Comando para ativar modo sono
            elif user_input.lower() == "dormir":
                autonomous_learner.start_learning_sleep()
                continue
                
            # Comando para desativar modo sono
            elif user_input.lower() == "acordar":
                autonomous_learner.stop_learning_sleep()
                continue
                
            elif user_input.lower() == "recursos":
                print("\n⚗️ Status do Laboratório:")
                print(f"Memória: {resource_status['memory_percent']}% ({resource_status['memory_used']}/{resource_status['memory_total']})")
                print(f"CPU: {resource_status['cpu_percent']}%")
                print(f"Interações: {resource_status['interactions']}")
                print(f"Tempo Operacional: {int(resource_status['uptime']//3600)}h {int((resource_status['uptime']%3600)//60)}min")
                if "alert" in resource_status:
                    print(f"\n{resource_status['alert']}")
                continue
                
            elif user_input.lower() == "consolidar":
                memory.consolidate_knowledge()
                continue
                
            elif user_input.lower() == "avaliar":
                print("\n🔍 Iniciando avaliação de aprendizado...")
                logging.info("Iniciando avaliação de aprendizado")
                evaluator.monthly_self_assessment(memory)
                continue
                
            elif user_input.lower() == "progresso":
                evaluator.show_learning_dashboard()
                continue
                
            elif user_input.lower() == "grafo":
                memory.visualize_knowledge_graph()
                continue
                
            elif user_input.startswith("validar "):
                concept = user_input[8:].strip()
                if concept:
                    result = memory.validator.cross_validate(concept, memory)
                    print(f"\n🔍 Resultado da validação para '{concept}':")
                    print(f"Status: {result['status'].upper()}")
                    print("Fontes:")
                    for i, source in enumerate(result['sources']):
                        print(f"{i+1}. {source['source']}")
                        print(f"   {source['text'][:100]}...")
                continue
                
            elif user_input.startswith("carregar_pdf "):
                file_path = user_input[13:].strip()
                if os.path.exists(file_path):
                    # Copiar PDF para biblioteca
                    pdf_name = os.path.basename(file_path)
                    dest_path = os.path.join(PDF_DIR, pdf_name)
                    
                    if not os.path.exists(dest_path):
                        shutil.copy(file_path, dest_path)
                    
                    # Processar PDF
                    result = memory.validator.read_pdf(dest_path, memory)
                    if result:
                        print(f"✅ PDF carregado com sucesso: {pdf_name}")
                        print(f"Conteúdo inicial: {result['text'][:100]}...")
                        logging.info(f"PDF carregado: {pdf_name}")
                    else:
                        print("⚠️ Falha ao processar PDF")
                        logging.warning(f"Falha ao processar PDF: {file_path}")
                else:
                    print("⚠️ Arquivo não encontrado")
                    logging.warning(f"Arquivo não encontrado: {file_path}")
                continue
                
            elif user_input.startswith("corrigir "):
                correction = user_input[9:].strip()
                memory.add(correction, source="correção", importance=1.5)
                print("✅ Conhecimento atualizado com prioridade máxima!")
                logging.info(f"Correção aplicada: {correction}")
                continue
                
            elif user_input.startswith("ensinar "):
                knowledge = user_input[8:].strip()
                if knowledge:
                    memory.add(knowledge, source="pesquisador", importance=1.0)
                    memory.add_knowledge_reference(knowledge)
                    print("✅ Conhecimento adicionado com sucesso!")
                    logging.info(f"Conhecimento adicionado: {knowledge[:50]}...")
                continue
                
            elif user_input.startswith("resumo "):
                topic = user_input[6:].strip()
                if not topic:
                    print("⚠️ Especifique a tópico para síntese")
                    continue
                    
                context_items = memory.retrieve(topic, k=5)
                context = " | ".join([corrected for _, _, corrected in context_items])
                
                if not context:
                    print(f"⚠️ Conhecimento insuficiente sobre '{topic}'")
                    continue
                    
                # Gerar resumo com animação
                stop_event = threading.Event()
                anim_thread = threading.Thread(target=animate_thinking, args=(stop_event, "Gerando resumo..."))
                anim_thread.start()
                
                try:
                    summary = generate_summary(topic, context)
                    print(f"\n📝 Síntese sobre '{topic}':")
                    print(summary)
                    memory.add(f"Resumo de {topic}: {summary}", source="síntese", importance=0.9)
                    logging.info(f"Resumo gerado para: {topic}")
                finally:
                    stop_event.set()
                    anim_thread.join()
                continue
                
            # Operações autônomas periódicas (apenas se não estiver em modo sono)
            if not autonomous_learner.learning_active and autonomous_counter % 5 == 0:
                # Análise passiva do conhecimento
                curiosity.passive_knowledge_analysis()
                
                # Exploração de interesses
                if exploration := curiosity.explore_interests():
                    print(f"\n🧠 Exploração Autônoma: {exploration}")
                    logging.info(f"Exploração autônoma: {exploration}")
                    
                    # Tentar responder a própria pergunta
                    context_items = memory.retrieve(exploration, k=3)
                    context = " | ".join([corrected for _, _, corrected in context_items])
                    
                    if context:
                        print("\n🔍 Investigando resposta...")
                        analysis = scientific_reasoning(exploration, context)
                        print(f"\n💡 Insight: {analysis[:300]}")
                        memory.add(f"Auto-investigação: {exploration}", source="curiosidade", importance=0.8)
                        memory.add(f"Auto-resposta: {analysis}", source="curiosidade", importance=0.85)
                        logging.info(f"Auto-investigação concluída: {exploration}")
            
            # Processamento de conhecimento científico
            context_items = memory.retrieve(user_input, k=4)
            context = " | ".join([corrected for _, _, corrected in context_items])
            
            if not context_items:
                print(f"\n❓ Território inexplorado: '{user_input}'. Contribua com conhecimento:")
                new_knowledge = input("Conhecimento: ").strip()
                if new_knowledge:
                    memory.add(new_knowledge, source="pesquisador", importance=0.8)
                    memory.add_knowledge_reference(new_knowledge)
                    # Validar automaticamente conhecimento novo
                    memory.validator.cross_validate(new_knowledge.split()[0], memory)
                    print("✅ Adicionado ao repositório científico!")
                    logging.info(f"Novo conhecimento adicionado: {new_knowledge[:50]}...")
                continue
                
            # Análise científica com referências
            print("\n🔬 Processando método científico com validação...")
            analysis = scientific_reasoning_with_references(user_input, context, context_items)
            
            # Verificar se a resposta contém a pergunta (indica falha na geração)
            if user_input.lower() in analysis.lower():
                analysis = "Desculpe, não tenho informações suficientes para responder isso. Poderia ensinar-me sobre o assunto?"
            
            print("\n🧪 ANÁLISE CIENTÍFICA:")
            print(analysis)
            
            # Avaliar utilidade dos itens de contexto
            for item, _, _ in context_items:
                # Avaliar utilidade baseada na relevância da resposta
                usefulness = 1.0 if analysis not in ["", "Desculpe"] else 0.2
                memory.record_usage_impact(item["id"], usefulness)
            
            # Detectar e responder a lacunas
            if gap := curiosity.detect_knowledge_gaps(analysis, user_input):
                print(f"\n🔍 {gap}")
                logging.info(f"Lacuna detectada: {gap}")
                
            # Gerar questões de pesquisa
            if research_question := curiosity.generate_research_question(memory):
                print(f"\n🤔 Questão de Pesquisa: {research_question}")
                logging.info(f"Questão de pesquisa gerada: {research_question}")
            
            # Atualizar memória científica
            memory.add(f"Pergunta: {user_input}", source="diálogo", importance=0.7)
            memory.add(f"Resposta: {analysis}", source="análise", importance=0.75)
            
            # Registrar em log científico
            log_scientific_interaction(user_input, analysis, context, resource_status)
            
            # Verificar necessidade de consolidação (preventiva)
            if "alert" in resource_status:
                print(f"\n{resource_status['alert']}")
                memory.consolidate_knowledge()
                memory.save_state(MEMORY_FILE)
            elif lab_monitor.interaction_count % 10 == 0:
                memory.consolidate_knowledge()
                
        except KeyboardInterrupt:
            print("\n⚠️ Interrupção experimental. Salvando estado...")
            logging.warning("Interrupção experimental. Salvando estado")
            memory.save_state(MEMORY_FILE)
            evaluator.save_assessment_state()
            autonomous_learner.stop_learning_sleep()  # Garantir que o modo sono seja desativado
            break
        except Exception as e:
            logging.error(f"Erro experimental: {str(e)}")
            print(f"⚠️ Erro experimental: {str(e)}")
            log_scientific_interaction(user_input, f"ERRO: {str(e)}", "", resource_status)

# ================================================================
# INICIALIZAÇÃO SEGURA DO LABORATÓRIO
# ================================================================
if __name__ == "__main__":
    # Configurações de baixo nível para compatibilidade
    torch.set_num_threads(1)
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    
    # Iniciar pesquisa científica
    scientific_research_loop()