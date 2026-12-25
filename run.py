import asyncio,json,os,urllib.request,re,time,sys,csv,shutil
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from lightrag import LightRAG,QueryParam
from lightrag.utils import EmbeddingFunc
from graphrag.query.context_builder.local_context import Entity,Relationship,build_relationship_context
os.chdir(Path(__file__).parent)
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine
ai=engine.config()
model=ai['model'];em=ai['embedding']
data=json.loads(Path('cases.json').read_text()); facts=data['facts']; tests=data['tests'][:int(os.getenv('N','9999'))]
methods=['Agentic','GraphRAG-local','LightRAG-hybrid','Ontology-agentic']
folder=Path('runs')/str(time.time_ns()); folder.mkdir(parents=True)
for file in ['cases.json','run.py','requirements.txt']: shutil.copy(file,folder)
log=[]
def api(path,**kw):
    if path=='chat':return engine.chat(ai,kw)
    with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:11434/api/'+path,json.dumps(kw).encode(),{'Content-Type':'application/json'}),timeout=180) as r:return json.load(r)
def embed(texts):
    x=api('embed',model=em,input=list(texts),truncate=False); log.append(dict(embed=x['prompt_eval_count'],texts=list(texts)));return np.array(x['embeddings'])
async def embeddings(texts,**kw):return embed(texts)
def ask(prompt):
    x=api('chat',model=model,think=False,stream=False,format='json',options=dict(temperature=0,seed=42,num_predict=120),messages=[dict(role='user',content=prompt)])
    raw=x['message']['content'];log.append(dict(input=x['prompt_eval_count'],output=x['eval_count'],prompt=prompt,response=raw,stop=x['done_reason']))
    try:a=json.loads(raw);return a if isinstance(a,dict) else {}
    except ValueError:return {}
async def disabled(*a,**kw):raise RuntimeError('Unmetered generation disabled')
def record(**row):
    row.update({k:sum(c.get(k,0) for c in log) for k in ['input','output','embed']});row['calls']=log.copy();log.clear()
    with (folder/'trace.jsonl').open('a') as f:print(json.dumps(row),file=f)
    return row

def ground(q):
    names=sorted([a for a in companies if a in q],key=q.index); period=re.findall(r'\d{4}-Q[1-4]',q);metrics=[m for m in ['customer','gross revenue','net revenue'] if m in q.lower().replace('logo','customer')]
    if len(period)!=1 or len(metrics)!=1 or not names:return 'clarify',[]
    keys=[(a,period[0],metrics[0]) for a in names]
    if not all(k in index for k in keys):return 'missing',[]
    return None,[index[k] for k in keys]
companies=sorted({v[0] for v in facts.values()})
def score(a,gold,ids,seen):
    value=a.get('answer'); refs=a.get('sources');valid=isinstance(refs,list) and all(isinstance(i,str) for i in refs) and sorted(refs)==sorted(ids) and set(ids)<=set(seen)
    correct=value==gold and (not isinstance(value,list) or all(type(x) in (float,int) for x in value))
    return correct,valid,correct and valid
async def main():
    global index
    docs={i:f'{i}: {a} {p} {m} churn = {v}%' for i,(a,p,m,v) in facts.items()}
    selected=engine.validate(ai)
    (folder/'models.json').write_text(json.dumps(selected));ask('Return JSON {"ready":true}');dim=embed(['warmup']).shape[1];log.clear()
    for method in methods:
        start=clock()
        if method=='Agentic':vectors=embed(docs.values())
        elif method=='Ontology-agentic':
            index={tuple(v[:3]):i for i,v in facts.items()};assert len(index)==len(facts)
        else:
            pairs={i:(a,f'{p} {m} churn') for i,(a,p,m,v) in facts.items()};nodes=sorted(set(sum(pairs.values(),())))
            if method=='GraphRAG-local':
                entities=[Entity(n,n,n) for n in nodes];edges=[Relationship(i,i,a,b,description=docs[i]) for i,(a,b) in pairs.items()];nv=embed(nodes)
            else:
                rag=LightRAG(working_dir=str(folder/'light'),llm_model_func=disabled,embedding_func=EmbeddingFunc(embedding_dim=dim,max_token_size=2048,func=embeddings),enable_llm_cache=False)
                await rag.initialize_storages()
                await rag.ainsert_custom_kg(dict(chunks=[dict(content=d,source_id=i,file_path=i) for i,d in docs.items()],entities=[dict(entity_name=n,entity_type='company' if n in companies else 'metric',description=n,source_id=next(i for i,v in pairs.items() if n in v)) for n in nodes],relationships=[dict(src_id=a,tgt_id=b,description=docs[i],keywords=b,source_id=i,weight=1.0) for i,(a,b) in pairs.items()]))
        record(method=method,phase='index',seconds=clock()-start)
    rows=[]
    for j,(q,gold,ids) in enumerate(tests):
        for method in methods[j%4:]+methods[:j%4]:
            start=clock();gate=None;retry=0
            if method=='Ontology-agentic':gate,rank=ground(q)
            elif method=='Agentic':rank=[list(docs)[k] for k in np.argsort(-(vectors@embed([q])[0]))]
            elif method=='GraphRAG-local':
                seeds=[e for e in entities if e.title in companies and e.title in q] or [entities[int(np.argmax(nv@embed([q])[0]))]]
                _,df=build_relationship_context(seeds,edges,top_k_relationships=len(edges));rank=df['id'].tolist() if len(df) else []
            else:
                res=await rag.aquery_data(q,param=QueryParam(mode='hybrid',ll_keywords=[c for c in companies if c in q] or [q],hl_keywords=[q],top_k=6,chunk_top_k=8,enable_rerank=False))
                if res.get('status')=='failure':raise RuntimeError(res)
                rank=list(dict.fromkeys(i for chunk in res['data']['chunks'] for i,d in docs.items() if d==chunk['content'].strip()))
                links=[i for edge in res['data']['relationships'] for i,d in docs.items() if d==edge.get('description')]
                assert links and rank,res
                rank=sorted(dict.fromkeys(rank+links),key=lambda i:-sum(1/(10+s.index(i)) for s in [rank,links] if i in s))
            seen=[]
            if gate:a={'answer':gate,'sources':[]}
            else:
                for retry in range(2):
                    seen=rank[:4 if not retry else 8]
                    prompt='Return JSON only: {"answer":[percentage numbers in requested company order],"sources":["D1"]}. Cite only matching IDs. Logo means customer. If metric or year unspecified use {"answer":"clarify","sources":[]}. If evidence missing use {"answer":"missing","sources":[]}. Never mix metrics or periods.\n'+q+'\n'+'\n'.join(docs[i] for i in seen)
                    a=ask(prompt)
                    val=a.get('answer')
                    if type(val) in (float,int) or isinstance(val,str) and re.fullmatch(r'\d+(?:\.\d+)?%?',val.strip()):a['answer']=[float(str(val).strip().rstrip('%'))]
                    if isinstance(a.get('answer'),list):a['answer']=[float(t.strip().rstrip('%')) if isinstance(t,str) and re.fullmatch(r'\d+(?:\.\d+)?%?',t.strip()) else t for t in a['answer']]
                    refs=a.get('sources');v=a.get('answer')
                    if method=='Ontology-agentic':
                        if refs==rank and v==[facts[i][-1] for i in rank]:break
                    elif isinstance(refs,list) and all(i in seen for i in refs) and (v=='clarify' or (isinstance(v,list) and len(v)==len(refs)>0)):break
                    if len(rank)<=len(seen) and method!='Ontology-agentic':break
            elapsed=clock()-start;correct,cited,passed=score(a,gold,ids,seen)
            rows.append(record(phase='query',method=method,question=q,expected=gold,expected_ids=ids,actual=a,seen=seen,retries=retry,seconds=elapsed,correct=correct,cited=cited,passed=passed,gate=gate))
    await rag.finalize_storages()
    with (folder/'summary.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['method','questions','correct','verified','input','output','embedding','retries','median_s','chat_tokens_per_verified','numeric_verified','chat_tokens_per_verified_numeric_on_numeric_subset','index_s','index_embedding'])
        for method in methods:
            r=[x for x in rows if x['method']==method];num=[x for x in r if isinstance(x['expected'],list)];idx=next(x for x in map(json.loads,(folder/'trace.jsonl').read_text().splitlines()) if x['phase']=='index' and x['method']==method)
            def efficiency(s):
                n=sum(x['passed'] for x in s);return round(sum(x['input']+x['output'] for x in s)/n,1) if n else 'NA'
            w.writerow([method,len(r),*[sum(x[k] for x in r) for k in ['correct','passed','input','output','embed','retries']],round(float(np.median([x['seconds'] for x in r])),3),efficiency(r),sum(x['passed'] for x in num),efficiency(num),round(idx['seconds'],7),idx['embed']])
    print(folder);print((folder/'summary.csv').read_text())
if __name__=='__main__':asyncio.run(main())
