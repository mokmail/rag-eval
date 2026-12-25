"""Bounded, in-memory imports of extractive QA datasets. No dataset code runs."""

import base64
import csv
import http.client
import io
import json
import os
import re
import time
import zipfile
import zlib
from urllib.parse import quote, urlencode, urlsplit

_MAX = 32 * 1024 * 1024
_HF = 'datasets-server.huggingface.co'
_KAGGLE = 'api.kaggle.com'
_RAW = 'raw.githubusercontent.com'
_STORAGE = 'storage.googleapis.com'


def _auth(host):
    token = os.getenv({_HF: 'HF_TOKEN', _RAW: 'GITHUB_TOKEN',
                       _KAGGLE: 'KAGGLE_API_TOKEN'}[host])
    if token:
        return {'Authorization': 'Bearer ' + token.strip()}
    if host == _KAGGLE:
        user, key = os.getenv('KAGGLE_USERNAME'), os.getenv('KAGGLE_KEY')
        if user and key:
            basic = base64.b64encode(f'{user}:{key}'.encode()).decode('ascii')
            return {'Authorization': 'Basic ' + basic}
    return {}


def _download(host, path):
    # HTTPSConnection never follows redirects or consults .netrc. Only Kaggle's
    # signed archive redirect is allowed; never forward credentials to storage.
    deadline = time.monotonic() + 45
    for hop in range(2):
        conn = http.client.HTTPSConnection(host, timeout=15)
        try:
            headers = {'User-Agent': 'rag-eval/1.0', 'Accept-Encoding': 'identity'}
            if not hop:
                headers.update(_auth(host))
            conn.request('GET', path, headers=headers)
            with conn.getresponse() as response:
                if host == _KAGGLE and response.status in (301, 302, 303, 307, 308):
                    dest = urlsplit(response.getheader('Location', ''))
                    if (dest.scheme != 'https' or dest.netloc not in (_STORAGE, _STORAGE + ':443')
                            or not dest.path.startswith('/kaggle-data-sets/')):
                        raise ValueError('Unexpected Kaggle download redirect')
                    host, path = _STORAGE, dest.path + '?' + dest.query
                    continue
                if host == _HF and response.status in (400,404,422,503):
                    try: detail=str(json.loads(response.read(4096)).get('error',''))[:150]
                    except Exception: detail=''
                    raise ValueError(f'Hugging Face HTTP {response.status}: {detail} Check whether the dataset viewer is available for this configuration and split.')
                if response.status != 200:
                    raise ValueError(f'{host}: HTTP {response.status}; check dataset ID, split and access')
                if response.length is not None and response.length > _MAX:
                    raise ValueError('Download exceeds 32 MiB')
                buf = bytearray()
                while time.monotonic() < deadline:
                    chunk = response.read1(65536)
                    if not chunk:
                        if response.length:
                            raise ValueError('Incomplete download')
                        return buf
                    buf.extend(chunk)
                    if len(buf) > _MAX:
                        raise ValueError('Download exceeds 32 MiB')
                raise ValueError('Download timed out')
        except (OSError, http.client.HTTPException) as exc:
            raise ValueError(f'Download failed from {host}: {type(exc).__name__}') from None
        finally:
            conn.close()


def _member(blob, filename):
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        files = [f for f in archive.infolist() if not f.is_dir()
                 and f.filename.lower().endswith(('.json', '.jsonl', '.csv', '.ndjson'))
                 and not f.filename.startswith('__MACOSX/')]
        if filename:
            files = [f for f in files if f.filename == filename]
        if not files:
            raise ValueError('No matching CSV, JSON or JSONL file in Kaggle archive')
        entry = min(files, key=lambda f: f.file_size)
        if entry.file_size > _MAX:
            raise ValueError('Selected file exceeds 32 MiB uncompressed')
        if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError('Unsupported ZIP compression')
        with archive.open(entry) as stream:
            return entry.filename, stream.read(_MAX + 1)


def _records(text):
    text = text.lstrip('\ufeff').strip()
    if not text.startswith(('{', '[')):
        yield from csv.DictReader(io.StringIO(text, newline=''), strict=True)
        return
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        for line in io.StringIO(text):
            if line.strip():
                yield json.loads(line)
        return
    if isinstance(doc, dict):
        doc = doc.get('data', doc.get('rows', doc))
    yield from doc if isinstance(doc, list) else [doc]


def _flat(records):
    for record in records:
        if not isinstance(record, dict):
            continue
        record = record.get('row', record)
        if not isinstance(record, dict):
            continue
        if 'paragraphs' not in record and 'qas' not in record:
            yield record
            continue
        paragraphs = record.get('paragraphs', [record])
        if isinstance(paragraphs, list):
            for p in paragraphs:
                if isinstance(p, dict) and isinstance(p.get('qas'), list):
                    for qa in p['qas']:
                        if isinstance(qa, dict):
                            yield dict(qa, context=p.get('context'))


def _answers(value, depth=0):
    if depth > 5:
        return
    if isinstance(value, dict):
        yield from _answers(value.get('text', value.get('answer')), depth + 1)
    elif isinstance(value, list):
        for item in value:
            yield from _answers(item, depth + 1)
    elif isinstance(value, str):
        value = value.strip()
        if depth == 0 and value.startswith(('[', '{')):
            try:
                decoded = json.loads(value)
            except json.JSONDecodeError:
                pass
            else:
                yield from _answers(decoded, depth + 1)
                return
        if value:
            yield value
    elif type(value) in (int, float):
        yield str(value)


def _rows(text, limit):
    rows = []
    for raw in _flat(_records(text)):
        fields = {re.sub('[^a-z0-9]', '', k.lower()): v for k, v in raw.items() if isinstance(k, str)}

        def pick(*keys):
            return next((fields[k] for k in keys if k in fields and fields[k] is not None), None)

        if str(pick('isimpossible', 'unanswerable')).lower() in ('true', '1'):
            continue
        q = pick('question', 'query', 'questiontext', 'prompt', 'q')
        c = pick('context', 'passage', 'paragraph', 'document', 'article', 'contexttext', 'text', 'story')
        a = pick('answers', 'answer', 'answertext', 'groundtruth', 'expectedanswer', 'reference', 'response', 'a')
        if not (isinstance(q, str) and q.strip() and isinstance(c, str) and c.strip()):
            continue
        answers = list(dict.fromkeys(ans for ans in _answers(a) if ans in c))
        if answers:
            rows.append({'question': q.strip(), 'context': c.strip(), 'answers': answers})
            if len(rows) == limit:
                break
    if not rows:
        raise ValueError('No extractive QA rows: need question, context and answer present in context')
    return rows


def splits(name):
    if not isinstance(name,str) or not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*(?:/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?',name) or len(name)>240:
        raise ValueError('Enter the Hugging Face dataset ID, e.g. rajpurkar/squad.')
    data=json.loads(_download(_HF,'/splits?'+urlencode({'dataset':name})))
    options={}
    for r in data.get('splits',[]):
        options.setdefault(r['config'],[]).append(r['split'])
    if not options:raise ValueError('No viewer-ready splits. Try again later or upload a CSV or JSON file.')
    return options


def load(spec: dict) -> dict:
    """Return the first 1–50 usable rows; HF samples the first 100 records."""
    if not isinstance(spec, dict):
        raise ValueError('Expected an import specification')
    provider = spec.get('provider')
    limit = spec.get('limit', 10)
    if isinstance(limit, str) and re.fullmatch('[0-9]{1,2}', limit):
        limit = int(limit)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError('limit must be an integer from 1 to 50')
    if provider == 'local':
        text = spec.get('text')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Provide CSV, JSON or JSONL text')
        if len(text) > _MAX or len(text.encode()) > _MAX:
            raise ValueError('Local input exceeds 32 MiB')
        name, source = 'Local QA', 'local'
    elif provider in ('hf', 'github', 'kaggle'):
        name = spec.get('id')
        if not isinstance(name, str) or len(name) > 1024:
            raise ValueError('Invalid dataset ID')
        parts = name.split('/')
        if (len(parts) < 4 if provider == 'github' else len(parts) not in ((1,2) if provider=='hf' else (2,))) or any(
                not re.fullmatch(r'[a-zA-Z0-9_.-]+', part) or part in ('.', '..') for part in parts):
            raise ValueError('Expected owner/repo/branch/path for GitHub or owner/name for HF and Kaggle')
        if provider == 'hf':
            config = spec.get('config') or ('plain_text' if name == 'rajpurkar/squad' else 'default')
            split = spec.get('split') or 'validation'
            if not all(isinstance(s, str) and len(s) <= 256 for s in (config, split)):
                raise ValueError('Invalid HF config or split')
            query = urlencode(dict(dataset=name, config=config, split=split, offset=0, length=100))
            try:
                blob = _download(_HF, '/rows?' + query)
            except ValueError as exc:
                if not any(code in str(exc) for code in ('422','404','503')):raise
                opts=splits(name)
                if split not in opts.get(config,[]):raise ValueError('Invalid configuration or split. Select from the available options: '+str(opts)[:230]) from None
                try:blob=_download(_HF,'/first-rows?'+urlencode(dict(dataset=name,config=config,split=split)))
                except ValueError:raise exc
            source = f'https://huggingface.co/datasets/{name}/viewer/{quote(config, safe="")}/{quote(split, safe="")}'
        elif provider == 'github':
            blob = _download(_RAW, '/' + name)
            source = f'https://{_RAW}/{name}'
        else:
            blob = _download(_KAGGLE, '/v1/datasets/download/' + name)
            try:
                member, blob = _member(blob, spec.get('file'))
            except (zipfile.BadZipFile, RuntimeError, EOFError, zlib.error) as exc:
                raise ValueError('Cannot read Kaggle ZIP; check credentials and dataset access') from exc
            source = f'https://www.kaggle.com/datasets/{name}?select={quote(member, safe="")}'
        text = blob.decode('utf-8-sig')
    else:
        raise ValueError('Unknown provider; use hf, kaggle, github or local')
    try:
        rows = _rows(text, limit)
    except (csv.Error, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('Invalid CSV, JSON or JSONL') from exc
    return {'name': name, 'rows': rows, 'source': source}
