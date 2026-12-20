"""Representacao numerica em tres camadas - ideia de Guilherme Maciel (20/12/2026),
refino dele no mesmo dia: associar a semantica e a taxonomia.

REGRAS DE EXTRACAO DE RELACOES TIPADAS (declaradas ANTES de extrair - qualquer
tipo sem regra aqui e LIMITE registrado, nao chute):
- e-um: padrao "<sujeito> e um/uma <classe>" no fato normalizado; sujeito = ultimo
  termo de conteudo antes do padrao, classe = primeiro termo de conteudo depois.
- parte-de: padrao "<sujeito> faz parte de/do/da <todo>" ou "e parte de <todo>".
- causa: verbo causal explicito (converte, produz, causa, gera) entre sujeito
  (ultimo termo antes do verbo) e objeto (primeiro termo de conteudo depois).
Cada relacao carrega o fato-fonte como evidencia. Tipos fora destas regras
(ex.: precede, mede-se-em) NAO sao extraidos neste prototipo: limite declarado.

Camadas: (1) numerica - feature hashing MD5 de trigramas, dim fixa (identidade,
nao significado); (2) estatistica - co-ocorrencia propagada pelos vetores-hash,
SVD gera eixos; (3) semantico-taxonomica - caminho area -> subarea -> conceito
a partir dos fatos fundacionais. Taxonomia ancora: distancia que a contradiz
vira ALERTA com destino registrado, nunca relacao automatica.
"""
import hashlib, re, unicodedata
import numpy as np

def norm(s):
    s = unicodedata.normalize('NFKD', s.lower())
    return ''.join(c for c in s if not unicodedata.combining(c))
STOP = set('que uma para com nas nos das dos sao ser ter foi como mais muito sobre entre quando onde pelo pela pelos pelas esse essa isso tambem pode podem deve devem partir grau forma outro outra outros outras cada unico unica'.split())
GENERICOS = set('estuda mede mostra relaciona organiza guarda contem libera faz parte'.split())

def tokens(s): return [t for t in re.findall(r'[a-z]{3,}', norm(s)) if t not in STOP]
def hash_vec(conceito, dim=64):
    v = np.zeros(dim); w = norm(conceito)
    for g in ([w[i:i+3] for i in range(len(w)-2)] or [w]):
        h = int(hashlib.md5(g.encode()).hexdigest(), 16)
        v[h % dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
    n = np.linalg.norm(v); return v / n if n else v

def extrair_relacoes(texto):
    """Aplica SOMENTE as regras declaradas no cabecalho. Retorna [(sujeito, tipo, objeto)]."""
    t = ' ' + norm(texto) + ' '; rels = []
    def antes(padrao_fim, texto_antes):
        cand = [x for x in re.findall(r'[a-z]{3,}', texto_antes) if x not in STOP]
        return cand[-1] if cand else None
    def depois(texto_depois):
        cand = [x for x in re.findall(r'[a-z]{3,}', texto_depois) if x not in STOP]
        return cand[0] if cand else None
    for m in re.finditer(r' e (um|uma) ', t):
        s, o = antes(None, t[:m.start()]), depois(t[m.end():])
        if s and o and s != o: rels.append((s, 'e-um', o))
    for m in re.finditer(r' faz parte (de|do|da) ', t):
        s, o = antes(None, t[:m.start()]), depois(t[m.end():])
        if s and o and s != o: rels.append((s, 'parte-de', o))
    for m in re.finditer(r' (converte|produz|causa|gera) ', t):
        s, o = antes(None, t[:m.start()]), depois(t[m.end():])
        if s and o and s != o: rels.append((s, 'causa', o))
    return rels

class Representacao:
    def __init__(self, fatos):  # fatos: [(texto, area, subarea)]
        self.fatos = fatos
        self.por_fato = [tokens(t) for t, _, _ in fatos]
        self.conceitos = sorted({c for cs in self.por_fato for c in cs})
        self.idx = {c: i for i, c in enumerate(self.conceitos)}
        # taxonomia com profundidade: area -> subarea -> conceito (fato fundacional ancora)
        self.caminho = {}
        for (t, area, sub), cs in zip(fatos, self.por_fato):
            for c in cs: self.caminho.setdefault(c, (area, sub))
        # relacoes tipadas com evidencia (fato-fonte)
        self.relacoes = []
        for (t, _, _), in [(f, ) for f in fatos]:
            for s, tipo, o in extrair_relacoes(t):
                self.relacoes.append({'sujeito': s, 'tipo': tipo, 'objeto': o, 'fato': t})
        # camada estatistica
        n = len(self.conceitos); co = np.zeros((n, n))
        for cs in self.por_fato:
            for a in cs:
                for b in cs:
                    if a != b: co[self.idx[a], self.idx[b]] += 1
        self.cooc = co
        H = np.stack([hash_vec(c) for c in self.conceitos])
        Cn = co / (np.linalg.norm(co, axis=1, keepdims=True) + 1e-9)
        self.X = H + Cn @ H
        Xc = self.X - self.X.mean(0)
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.coords = U[:, :3] * S[:3]
        self.var = (S ** 2 / np.sum(S ** 2))[:3]
    def vizinhos(self, c, k=3):
        i = self.idx[c]; d = np.linalg.norm(self.coords - self.coords[i], axis=1)
        return [(self.conceitos[j], round(float(d[j]), 3)) for j in np.argsort(d) if j != i][:k]
    def coerencia_ramo(self, k=3):
        """Fracao dos k vizinhos mais proximos que estao na MESMA area do conceito."""
        tot = ok = 0
        for c in self.conceitos:
            for nb, _ in self.vizinhos(c, k):
                tot += 1; ok += self.caminho[nb][0] == self.caminho[c][0]
        return round(ok / tot, 3) if tot else 0.0
    def alertas(self):
        """Distancia x taxonomia: vizinho mais proximo de outra area. Cada alerta
        recebe um DESTINO: ruido lexical (termo generico compartilhado) ou alerta
        aberto (ponte possivel, so vira relacao se um fato a declarar)."""
        out = []
        for c in self.conceitos:
            nb, dist = self.vizinhos(c, 1)[0]
            if self.caminho[nb][0] != self.caminho[c][0]:
                destino = ('ruido lexical: termo generico compartilhado entre fatos'
                           if c in GENERICOS or nb in GENERICOS else
                           'alerta aberto: ponte possivel entre areas, sem fato que a declare - nao promovida a relacao')
                out.append({'conceito': c, 'area': self.caminho[c][0], 'vizinho': nb,
                            'area_vizinho': self.caminho[nb][0], 'distancia': dist, 'destino': destino})
        return out
    def centroide(self, area=None, subarea=None):
        ids = [self.idx[c] for c in self.conceitos
               if (area is None or self.caminho[c][0] == area) and (subarea is None or self.caminho[c][1] == subarea)]
        return np.round(self.coords[ids].mean(0), 3).tolist() if ids else None

def estabilidade_split_half(fatos):
    """Estabilidade dos eixos: divide o corpus em duas metades, recomputa e mede
    a sobreposicao media dos 3 vizinhos dos conceitos comuns (Jaccard)."""
    # divisao ESTRATIFICADA (fatos alternados): as duas metades cobrem todas as
    # areas; uma divisao em blocos por area mediria a taxonomia, nao a estabilidade.
    a, b = Representacao(fatos[::2]), Representacao(fatos[1::2])
    comuns = [c for c in a.conceitos if c in b.idx]
    vals = []
    for c in comuns:
        sa = {x for x, _ in a.vizinhos(c, 3)}; sb = {x for x, _ in b.vizinhos(c, 3)}
        vals.append(len(sa & sb) / len(sa | sb) if sa | sb else 0.0)
    return {'conceitos_comuns': len(comuns), 'jaccard_medio_vizinhos': round(float(np.mean(vals)), 3) if vals else 0.0}
