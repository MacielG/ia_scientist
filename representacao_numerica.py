"""Representacao numerica em tres camadas - ideia de Guilherme Maciel (20/12/2026).
Camada 1 numerica: feature hashing deterministico (MD5 de n-gramas, dim fixa, com sinal).
Camada 2 estatistica: linha de co-ocorrencia somada ao vetor; SVD/PCA gera eixos.
Camada 3 semantico-taxonomica: caminho area->conceito a partir dos fatos fundacionais;
relacoes tipadas so quando o padrao do fato sustenta (causa: 'converte','produz').
Amarracao: eixos tambem por ramo; distancia que contradiz taxonomia = ALERTA, nao verdade.
O numero representa identidade+uso observado nesta base. NAO representa significado
em si, verdade cientifica, nem relacao que o fato nao declare.
"""
import hashlib, re, unicodedata
import numpy as np

def norm(s):
    s=unicodedata.normalize('NFKD',s.lower()); return ''.join(c for c in s if not unicodedata.combining(c))
def tokens(s): return re.findall(r'[a-z]{3,}', norm(s))
STOP=set('que uma para com nas nos das dos sao ser ter foi como mais muito sobre entre quando onde pelo pela pelos pelas esse essa isso tambem pode podem deve devem partir'.split())
def conceitos(fato):
    return sorted({t for t in tokens(fato) if t not in STOP})
def hash_vec(conceito, dim=64):
    v=np.zeros(dim)
    w=norm(conceito)
    grams=[w[i:i+3] for i in range(len(w)-2)] or [w]
    for g in grams:
        h=int(hashlib.md5(g.encode()).hexdigest(),16)
        v[h%dim]+= 1.0 if (h>>8)%2==0 else -1.0
    n=np.linalg.norm(v); return v/n if n else v

class Representacao:
    def __init__(self, fatos):  # fatos: list[(texto, fonte)]
        self.fatos=fatos
        self.por_fato=[conceitos(t) for t,_ in fatos]
        self.conceitos=sorted({c for cs in self.por_fato for c in cs})
        self.idx={c:i for i,c in enumerate(self.conceitos)}
        # taxonomia: area = 1a palavra do fato fundacional em que o conceito aparece
        self.area={}
        for (t,fonte),cs in zip(fatos,self.por_fato):
            if fonte=='conhecimento_fundamental':
                area=t.strip().split()[0].rstrip(':,')
                for c in cs: self.area.setdefault(c,area)
        for c in self.conceitos: self.area.setdefault(c,'Outros conceitos')
        # relacoes tipadas: causa apenas se o fato contem verbo causal explicito
        self.relacoes=[]
        for (t,_),cs in zip(fatos,self.por_fato):
            if any(v in norm(t) for v in (' converte ',' produz ',' causa ')):
                for a in cs:
                    for b in cs:
                        if a<b: self.relacoes.append((a,'pode-causar/participa-de',b))
        # camada 2: co-ocorrencia
        n=len(self.conceitos); co=np.zeros((n,n))
        for cs in self.por_fato:
            for a in cs:
                for b in cs:
                    if a!=b: co[self.idx[a],self.idx[b]]+=1
        self.cooc=co
        H=np.stack([hash_vec(c) for c in self.conceitos])
        Cn=co/(np.linalg.norm(co,axis=1,keepdims=True)+1e-9)
        self.X=H + Cn @ H  # uso: co-ocorrencia propagada pelos vetores-hash dos vizinhos
        # eixos SVD
        Xc=self.X-self.X.mean(0)
        U,S,Vt=np.linalg.svd(Xc,full_matrices=False)
        self.coords=U[:,:3]*S[:3]; self.var=(S**2/np.sum(S**2))[:3]; self.eixos=Vt[:3]
    def vizinhos(self,c,k=3):
        i=self.idx[c]; d=np.linalg.norm(self.coords-self.coords[i],axis=1)
        o=np.argsort(d); return [(self.conceitos[j],round(float(d[j]),3)) for j in o if j!=i][:k]
    def alertas(self):
        out=[]
        for c in self.conceitos:
            for nb,_ in self.vizinhos(c,1):
                if self.area[nb]!=self.area[c] and self.area[c]!='Outros conceitos' and self.area[nb]!='Outros conceitos':
                    out.append((c,self.area[c],nb,self.area[nb])); break
        return out
    def centroide_area(self,area):
        ids=[self.idx[c] for c in self.conceitos if self.area[c]==area]
        return np.round(self.coords[ids].mean(0),3).tolist() if ids else None
