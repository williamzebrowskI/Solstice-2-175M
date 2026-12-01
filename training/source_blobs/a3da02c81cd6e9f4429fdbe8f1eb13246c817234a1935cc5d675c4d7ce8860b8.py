"""Freeze the two independent QA splits and exclude overlaps with ARC."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import sys
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNTIME = ROOT / 'pretraining/prepared/parent2000_generalize_20261109/runtime'
sys.path.insert(0,str(RUNTIME))
from sml_v1.common import atomic_json, file_sha256, read_json
from sml_v1.tokenization import Tokenizer

RUN = ROOT/'pretraining/runs/solstice_80b_race_openbook'
REF = ROOT/'reports/benchmarks/deep44-final-80b-arc-piqa-fp32-20261126'
PIN = REF/'choices/checkpoint'
HUB = Path.home()/'.cache/huggingface/hub'
RACE = HUB/'datasets--ehovy--race/snapshots/2fec9fd81f1dc971569a9b729c43f2f0e6436637'
OB = HUB/'datasets--allenai--openbookqa/snapshots/388097ea7776314e93a529163e0fea805b8a6454/additional'
ARC = HUB/'datasets--allenai--ai2_arc/snapshots/210d026faf9955653af8916fad021475a3f00453'
SEED = 47291

def normal(s):
    return ' '.join(re.findall(r'[a-z0-9]+',s.lower()))

class Questions:
    def __init__(self):
        self.exact=set()
        self.grams=defaultdict(list)

    def add(self,s):
        self.exact.add(normal(s))
        words=normal(s).split()
        group=frozenset(words)
        for i in range(len(words)-2):
            self.grams[tuple(words[i:i+3])].append(group)

    def near(self,s):
        words=normal(s).split()
        if ' '.join(words) in self.exact:
            return True
        group=set(words)
        return any(len(group&g)>=.8*len(group|g) for i in range(len(words)-2)
                   for g in self.grams.get(tuple(words[i:i+3]),()))

def main():
    tok=Tokenizer(PIN/'tokenizer')
    blocked=Questions()
    arc=list(ARC.glob('*/*.parquet'))
    if len(arc)!=6: raise ValueError('All ARC splits required for overlap exclusion')
    for f in arc:
        for q in pq.read_table(f,columns=['question'])['question'].to_pylist():
            blocked.add(q)
    rng=random.Random(SEED)
    dev_stems=Questions()
    dev_articles=set()
    receipt={}
    data={}
    for stage in ('race','openbook'):
        data[stage]={}
        for split in ('validation','train'):
            kept=[]
            kinds=['middle','high'] if stage=='race' else ['science']
            for kind in kinds:
                file=(RACE/kind if stage=='race' else OB)/f'{split}-00000-of-00001.parquet'
                rows=pq.read_table(file).to_pylist()
                rng.shuffle(rows)
                count=0
                drops=Counter()
                seen=set()
                limit=(128 if split=='validation' else 2048) if stage=='race' else len(rows)
                for r in rows:
                    if stage=='race':
                        q=r['question'].strip()
                        article=r['article'].strip()
                        options=r['options']
                        gold=ord(r['answer'])-ord('A')
                        rid=r['example_id']+'|'+q
                        context='Passage: '+article+'\nQuestion: '+q+'\nAnswer:'
                    else:
                        q=r['question_stem'].strip()
                        article=''
                        options=r['choices']['text']
                        gold=r['choices']['label'].index(r['answerKey'])
                        rid=r['id']
                        context='Question: '+q+'\nAnswer:'
                    options=[a.strip() for a in options]
                    key=(normal(article),normal(q))
                    if len(options)!=4 or len({normal(a) for a in options})!=4 or not all(normal(a) for a in options) or not 0<=gold<4:
                        drops['malformed']+=1
                        continue
                    if key in seen or blocked.near(q):
                        drops['overlap']+=1
                        continue
                    if split=='train' and ((article and key[0] in dev_articles) or (not article and dev_stems.near(q))):
                        drops['dev_overlap']+=1
                        continue
                    pref=tok.encode(context)
                    ends=[tok.encode(' '+a) for a in options]
                    if len(pref)+max(map(len,ends))>(512 if article else 192) or max(map(len,ends))>64:
                        drops['length']+=1
                        continue
                    if any(tok.encode(context+' '+a)!=pref+b for a,b in zip(options,ends)):
                        drops['boundary']+=1
                        continue
                    seen.add(key)
                    if split=='validation':
                        dev_stems.add(q)
                        if article: dev_articles.add(key[0])
                    kept.append(dict(id=rid,kind=kind,context=context,options=options,gold=gold))
                    count+=1
                    if count==limit: break
                if stage=='race' and count!=limit: raise ValueError('Insufficient RACE questions')
                receipt[f'{stage}/{kind}/{split}']=dict(available=len(rows),selected=count,excluded=dict(drops),sha256=file_sha256(file))
            rng.shuffle(kept)
            data[stage][split]=kept
    out=RUN/'data.json'
    if out.exists() and data!=read_json(out): raise ValueError('Existing data differ')
    atomic_json(out,data)
    atomic_json(RUN/'data_receipt.json',dict(seed=SEED,sources=receipt,arc_overlaps='exclude canonical or near-duplicate question stems across all ARC splits',race_revision=RACE.name,openbook_revision=OB.parent.name))
    print({s:{p:len(a) for p,a in v.items()} for s,v in data.items()},flush=True)
if __name__=='__main__':
    main()
