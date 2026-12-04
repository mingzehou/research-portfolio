"""Loopback HTTP service for the BioClaw workspace."""
import json
import mimetypes
import os
import traceback
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs,unquote
from .store import Store,ROOT
from .model import Model
from .skills import Skills
from .knowledge import Knowledge
from .agent import Agent


class Application:
    def __init__(self,directory):
        self.store=Store(directory)
        self.model=Model()
        self.skills=Skills(self.store)
        self.knowledge=Knowledge(self.store,self.model)
        self.agent=Agent(self.store,self.skills,self.model,self.knowledge)
        if not self.store.rows('SELECT id FROM sessions'):
            self.store.create_session('表达矩阵分析')

    def get(self,path,query):
        if path=='/api/health':
            return {'status':'ok','product':'bioclaw-portfolio','model':self.model.available,
                'embedding':bool(self.model.key and self.model.embedding_model),'version':'1.0.0'}
        if path=='/api/skills':
            return {'items':self.skills.list()}
        if path.startswith('/api/skills/') and path.endswith('/evaluate'):
            slug=path.split('/')[-2]
            return self.skills.evaluate(slug)
        if path.startswith('/api/skills/') and path.endswith('/history'):
            slug=path.split('/')[-2]
            return {'items':self.skills.history(slug)}
        if path=='/api/sessions':
            return {'items':self.store.rows('SELECT * FROM sessions ORDER BY created DESC')}
        if path=='/api/workspace':
            return self.store.snapshot(query.get('session',[''])[0])
        raise LookupError('接口不存在。')

    def post(self,path,body):
        session=body.get('session','')
        if path=='/api/sessions':
            return self.store.create_session(str(body.get('title','新的研究任务')))
        if path=='/api/files':
            return self.agent.upload(session,body['name'],body['content'])
        if path=='/api/examples':
            return self.agent.example(session,body.get('slug','heatmap'))
        if path=='/api/plans':
            return self.agent.plan(session,body['goal'],body.get('mode','auto'),body.get('fileIds',[]),
                body.get('slug'),body.get('parameters'),body.get('useModel') is True,body.get('skillChain'))
        if path=='/api/execute':
            return self.agent.execute(session,body['planId'],body['digest'],body.get('approvedFiles',[]),body.get('approved'))
        if path=='/api/rerun':
            return self.agent.rerun(session,body['runId'])
        if path=='/api/skills/state':
            return self.skills.set_state(body['slug'],body['action'])
        if path=='/api/skills/import':
            return self.skills.import_zip(body['content'],body.get('sha256',''))
        if path=='/api/skills/scaffold':
            return self.skills.scaffold(body)
        if path=='/api/knowledge':
            return self.knowledge.index(session,body['name'],body['content'])
        if path=='/api/knowledge/search':
            return {'items':self.knowledge.search(session,body['query'],body.get('documentIds'))}
        if path=='/api/knowledge/delete':
            self.knowledge.delete(session,body['id'])
            return {'ok':True}
        if path=='/api/chat':
            return self.agent.chat(session,body['goal'],body.get('documentIds',[]),body.get('useModel') is True)
        raise LookupError('接口不存在。')


def handler_for(application):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,format,*args):
            if os.environ.get('BIOCLAW_VERBOSE')=='1':
                super().log_message(format,*args)

        def allowed(self):
            host=urlparse('http://'+self.headers.get('Host','')).hostname
            if host not in ('127.0.0.1','localhost','::1'):
                return False
            origin=self.headers.get('Origin')
            allowed_origins={f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}',
                'http://127.0.0.1:5173','http://localhost:5173'}
            return origin is None or origin in allowed_origins

        def send(self,data,status=200,content_type='application/json; charset=utf-8'):
            raw=json.dumps(data,ensure_ascii=False,allow_nan=False).encode() if isinstance(data,(dict,list)) else data
            self.send_response(status)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(raw)))
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','same-origin')
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if not self.allowed():
                return self.send({'error':'请求来源不受支持。'},403)
            parsed=urlparse(self.path)
            if parsed.path.startswith('/api/'):
                return self.dispatch(lambda:application.get(parsed.path,parse_qs(parsed.query)))
            base=ROOT/'dist'
            if not base.exists():
                return self.send(b'Run npm run build or npm run dev.',404,'text/plain')
            relative=unquote(parsed.path).lstrip('/')
            path=(base/relative).resolve()
            if not path.is_relative_to(base.resolve()):
                return self.send({'error':'路径无效。'},403)
            if not path.is_file():
                if Path(relative).suffix:
                    return self.send({'error':'文件不存在。'},404)
                path=base/'index.html'
            content_type=mimetypes.guess_type(path)[0] or 'application/octet-stream'
            if path.suffix=='.js':content_type='text/javascript'
            self.send(path.read_bytes(),content_type=content_type)

        def do_POST(self):
            if not self.allowed():
                return self.send({'error':'请求来源不受支持。'},403)
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':
                return self.send({'error':'请使用 JSON 请求。'},415)
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=22*1024*1024:
                    return self.send({'error':'请求体大小超出限制。'},413)
                body=json.loads(self.rfile.read(length))
                if not isinstance(body,dict):raise ValueError()
            except (ValueError,UnicodeError):
                return self.send({'error':'JSON 格式无效。'},400)
            self.dispatch(lambda:application.post(urlparse(self.path).path,body))

        def dispatch(self,callback):
            try:
                self.send(callback())
            except (ValueError,TypeError,KeyError) as exc:
                self.send({'error':str(exc) or '请求参数无效。'},400)
            except LookupError as exc:
                self.send({'error':str(exc)},404)
            except Exception:
                traceback.print_exc()
                self.send({'error':'服务内部错误，请查看本地日志。'},500)
    return Handler


def main():
    app=Application(os.environ.get('BIOCLAW_DATA_DIR',str(ROOT/'.local')))
    port=int(os.environ.get('BIOCLAW_PORT','8765'))
    server=ThreadingHTTPServer(('127.0.0.1',port),handler_for(app))
    print(f'BioClaw workspace: http://127.0.0.1:{port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
