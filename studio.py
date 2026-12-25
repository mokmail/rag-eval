import os,sys,json,csv,subprocess,re,threading,hashlib,functools,urllib.request,urllib.parse
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
root=Path(__file__).resolve().parent
os.chdir(root);sys.path.insert(0,str(root))
import engine
port=int(os.getenv('LAB_PORT','8794'));host=f'127.0.0.1:{port}'
Path('runs').mkdir(exist_ok=True)
lib=Path('datasets');lib.mkdir(exist_ok=True)
lock=threading.Lock();job=None;previous=set();error='';active='churn';total=0

def read(p):return json.loads(p.read_text())
def library():
 items=[dict(id='churn',name='Churn • definitions & periods',size=len(read(Path('cases.json'))['tests']),source='Built-in synthetic pilot')]
 for p in sorted(lib.glob('*.json'),key=lambda p:p.stat().st_mtime,reverse=True):
  d=read(p);items.append(dict(id=p.stem,name=d['name'],size=len(d['rows']),source=d.get('source','Imported')))
 return items
@functools.lru_cache(maxsize=256)
def result(id):
 d=Path('runs')/id;f=d/'dataset.json';ds=read(f) if f.exists() else {}
 summary=list(csv.DictReader((d/'summary.csv').read_text().splitlines()))
 if not summary or len(summary)!=(3 if ds else 4):raise ValueError('Incomplete run')
 return dict(id=id,dataset=ds.get('id','churn'),name=ds.get('name','Churn pilot'),summary=summary,legacy=id=='1798211010085495000',models=read(d/'models.json') if (d/'models.json').exists() else {})
def history():
 out=[]
 for p in sorted(Path('runs').glob('*/summary.csv'),reverse=True):
  if p.parent.name.isdigit() and (not job or p.parent.name in previous):
   try:out.append(result(p.parent.name))
   except (ValueError,OSError,KeyError):pass
 return out

def state():
 global job,error
 if job and job.poll() is not None:
  if job.returncode or not any(p.parent.name not in previous for p in Path('runs').glob('*/summary.csv')):error=Path('dashboard.log').read_text(errors='replace')[-650:] or 'Run failed'
  job=None
 count=0
 if job:
  for p in Path('runs').glob('*/trace.jsonl'):
   if p.parent.name not in previous:count+=len(re.findall(rb'"phase"\s*:\s*"query"',p.read_bytes()))
 return dict(running=bool(job),count=count,total=total,error=error,active=active,runs=[x['id'] for x in history()])
def start(id,spec):
 global job,previous,active,total,error
 state()
 if job:raise ValueError('Another evaluation is still running.')
 item=next((x for x in library() if x['id']==id),None)
 if not item:raise ValueError('Choose a saved dataset.')
 ai=engine.saved()
 if spec.get('ai')!=ai or (ai['provider']!='Ollama' and not spec.get('consent')):raise ValueError('Refresh and confirm the provider before running.')
 engine.validate(ai)
 env={k:v for k,v in os.environ.items() if k not in ('MODEL','N','GITHUB_TOKEN','HF_TOKEN','KAGGLE_API_TOKEN','KAGGLE_KEY',*[x[2] for x in engine.HOSTS.values()])}
 env['LAB_AI']=json.dumps(ai)
 if ai['provider'] in engine.HOSTS:
  var=engine.HOSTS[ai['provider']][2];env[var]=engine.keys.get(ai['provider']) or os.getenv(var)
 previous={p.name for p in Path('runs').iterdir()};active=id;error='';total=item['size']*(4 if id=='churn' else 3)
 args=['run.py'] if id=='churn' else ['qa.py',str(lib/(id+'.json'))]
 with open('dashboard.log','w') as f:job=subprocess.Popen([sys.executable,'-I',*args],stdout=f,stderr=f,env=env)
 return state()

def search(spec):
 q=urllib.parse.quote_plus(spec['query'][:100]);hf=spec['provider']=='hf'
 url='https://huggingface.co/api/datasets?limit=12&search='+q if hf else 'https://www.kaggle.com/api/v1/datasets/list?search='+q
 with urllib.request.urlopen(url,timeout=18) as res:rows=json.loads(res.read(4000000))
 return [(r['id'] if hf else r['ref']) for r in rows[:12]]
class Handler(BaseHTTPRequestHandler):
 def send(self,b,m='application/json',code=200):
  if not isinstance(b,bytes):b=json.dumps(b).encode()
  self.send_response(code);self.send_header('Content-Type',m);self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'self'; base-uri 'none'");self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def do_POST(self):
  if self.headers.get('Host')!=host or self.headers.get('X-Lab')!='run' or self.headers.get('Origin','http://'+host)!='http://'+host:return self.send_error(403)
  try:
   n=int(self.headers.get('Content-Length','0'))
   if not 0<n<=12000000:raise ValueError('Upload a smaller sample (under 10 MB).')
   spec=json.loads(self.rfile.read(n))
   if self.path=='/settings':return self.send(engine.settings(spec))
   if self.path=='/run':
    with lock:return self.send(start(spec['dataset'],spec))
   if self.path=='/splits':
    import providers
    return self.send(providers.splits(spec['id']))
   if self.path=='/search':return self.send(search(spec))
   if self.path=='/import':
    import providers
    d=providers.load(spec)
    if spec.get('provider')=='local':d['name']='Local · '+Path(str(spec.get('id','QA'))).name[:100]
    d['name']+=f" · {len(d['rows'])} QA"
    id=hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:20];d['id']=id
    with lock:
     p=lib/(id+'.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d));tmp.replace(p)
    return self.send(dict(id=id,size=len(d['rows']),sample=d['rows'][0]))
   self.send_error(404)
  except Exception as e:self.send(dict(error=str(e)[:350] if isinstance(e,ValueError) else 'Could not load data. Check the dataset ID, file, access and network connection.'),code=400)
 def do_GET(self):
  if self.headers.get('Host')!=host:return self.send_error(403)
  if self.path=='/settings':
   try:return self.send(engine.info())
   except Exception:return self.send(dict(error='Start Ollama to load available models.'),code=503)
  if self.path=='/':return self.send(Path('studio.html').read_bytes(),'text/html; charset=utf-8')
  with lock:
   if self.path=='/status':return self.send(state())
   if self.path=='/catalog':return self.send(dict(datasets=library(),history=history()))
  match=re.fullmatch(r'/(\d+)/(data|summary.csv|trace.jsonl)',self.path)
  if not match or not (Path('runs')/match[1]/'summary.csv').exists():return self.send_error(404)
  d=Path('runs')/match[1]
  if match[2]!='data':return self.send((d/match[2]).read_bytes(),'application/octet-stream')
  self.send([json.loads(l) for l in (d/'trace.jsonl').read_text().splitlines() if l.strip()])
ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
