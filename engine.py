import os,json,http.client,re
from pathlib import Path
DEFAULT=dict(provider='Ollama',model='qwen3:1.7b',embedding='nomic-embed-text:latest')
HOSTS={'OpenAI':('api.openai.com','/v1','OPENAI_API_KEY'),'OpenRouter':('openrouter.ai','/api/v1','OPENROUTER_API_KEY'),'Groq':('api.groq.com','/openai/v1','GROQ_API_KEY')}
keys={};file=Path('ai-settings.json')
def saved():return json.loads(file.read_text()) if file.exists() else DEFAULT.copy()
def config():return json.loads(os.environ['LAB_AI']) if 'LAB_AI' in os.environ else dict(DEFAULT,model=os.getenv('MODEL') or DEFAULT['model'])
def call(p,route,body=None):
 headers={'Content-Type':'application/json'}
 if p in HOSTS:
  host,prefix,var=HOSTS[p];key=keys.get(p) or os.getenv(var)
  if not key:raise ValueError('Enter an API key or configure '+var)
  headers['Authorization']='Bearer '+key;conn=http.client.HTTPSConnection(host,timeout=100)
 else:conn=http.client.HTTPConnection('127.0.0.1',11434,timeout=180);prefix='/api'
 try:
  conn.request('POST' if body else 'GET',prefix+route,json.dumps(body).encode() if body else None,headers);res=conn.getresponse()
  if res.status!=200:raise ValueError(f'{p} returned HTTP {res.status}. Check model access, quota and JSON support.')
  return json.load(res)
 except (OSError,http.client.HTTPException):raise ValueError('Cannot reach '+p+'. Check connection or start Ollama.') from None
 finally:conn.close()
def inventory():
 tags=call('Ollama','/tags')['models'];d={'Ollama':[],'Ollama Cloud':[],'embedding':[]}
 for x in tags:
  name=x['name'];caps=x.get('capabilities',[]);remote=bool(x.get('remote_host') or x.get('remote_model') or 'cloud' in name)
  if not remote and ('embedding' in caps or 'embed' in name):d['embedding'].append(name)
  elif 'completion' in caps or not caps:d['Ollama Cloud' if remote else 'Ollama'].append(name)
 return tags,d
def info():
 _,d=inventory();return dict(saved=saved(),choices=d,auth={p:bool(keys.get(p) or os.getenv(v[2])) for p,v in HOSTS.items()})
def validate(c):
 tags,d=inventory();p=c['provider'];m=c['model'];e=c['embedding']
 if e not in d['embedding']:raise ValueError('Select an installed local embedding model.')
 if p in HOSTS:
  if not re.fullmatch(r'[A-Za-z0-9._:/+-]{1,180}',m):raise ValueError('Enter a model ID.')
  if not (keys.get(p) or os.getenv(HOSTS[p][2])):raise ValueError('Connect '+p+' first.')
 elif p not in ('Ollama','Ollama Cloud') or m not in d[p]:raise ValueError('Select an available model from this provider.')
 return {x['name']:x['digest'] for x in tags if x['name']==e or (p=='Ollama' and x['name']==m)} | ({} if p=='Ollama' else {'provider':p,'model':m})
def chat(c,payload):
 p=c['provider'];payload['model']=c['model']
 if p not in HOSTS:
  if p=='Ollama Cloud':payload.pop('think',None);payload['options']['num_predict']=1536
  x=call(p,'/chat',payload)
 else:
  b=dict(model=c['model'],messages=payload['messages'],response_format={'type':'json_object'},stream=False)
  b['max_completion_tokens' if p=='OpenAI' else 'max_tokens']=1536
  r=call(p,'/chat/completions',b);u=r['usage'];choice=r['choices'][0];x=dict(message={'content':choice['message']['content']},prompt_eval_count=u['prompt_tokens'],eval_count=u['completion_tokens'],done_reason=choice.get('finish_reason'))
 if not x['message']['content'] or not all(isinstance(x.get(k),int) for k in ('prompt_eval_count','eval_count')):raise ValueError('Model returned no answer or token usage. Select a JSON-capable chat model.')
 return x
def settings(spec):
 p=spec['provider'];action=spec['action'];key=spec.get('key','').strip()
 if p not in (*HOSTS,'Ollama','Ollama Cloud'):raise ValueError('Unknown provider')
 if action=='forget':keys.pop(p,None);return info()
 if key and p in HOSTS:
  if not re.fullmatch('[!-~]{5,1000}',key):raise ValueError('Invalid key format')
  keys[p]=key
 if action=='list':return dict(models=sorted(x['id'] for x in call(p,'/models')['data']) if p in HOSTS else inventory()[1][p])
 c={k:spec[k] for k in DEFAULT};validate(c)
 if action=='test':
  r=chat(c,dict(messages=[dict(role='user',content='Return only JSON: {"ok":true}')],think=False,stream=False,format='json',options=dict(temperature=0,num_predict=120)))
  if not isinstance(json.loads(r['message']['content']),dict):raise ValueError('Model did not return JSON.')
  dim=len(call('Ollama','/embed',dict(model=c['embedding'],input=['test']))['embeddings'][0]);return dict(tokens=r['prompt_eval_count']+r['eval_count'],dimensions=dim)
 if action!='save':raise ValueError('Invalid action')
 tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(c));tmp.replace(file);return info()
