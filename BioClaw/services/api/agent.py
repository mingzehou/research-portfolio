"""Goal routing, immutable plans, explicit authorization and traceable execution."""
import hashlib
import json
from pathlib import Path
from .analysis import analyze
from .knowledge import tokenize
from .store import uid,now,ROOT


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))


class Agent:
    def __init__(self,store,skills,model,knowledge):
        self.store,self.skills,self.model,self.knowledge=store,skills,model,knowledge

    def upload(self,session,name,content):
        self.store.session(session)
        if Path(name).suffix.lower() not in ('.csv','.tsv','.txt'):
            raise ValueError('分析附件支持 CSV、TSV 和 TXT。')
        if not content.strip() or len(content.encode())>4*1024*1024:
            raise ValueError('文件不能为空，且不得超过 4 MB。')
        item={'id':uid(),'name':Path(name).name,'sha256':hashlib.sha256(content.encode()).hexdigest()}
        self.store.execute('INSERT INTO files VALUES(?,?,?,?,?,?)',(item['id'],session,item['name'],content,item['sha256'],now()))
        return item

    def example(self,session,slug):
        skill=self.skills.get(slug)
        example=skill['inputContract']['examples'][0]['path']
        path=ROOT/'packages/skills'/slug/example
        return self.upload(session,path.name,path.read_text(encoding='utf-8-sig'))

    def plan(self,session,goal,mode,file_ids,slug=None,params=None,use_model=False):
        self.store.session(session)
        if not goal.strip() or len(goal)>4000:
            raise ValueError('请输入 1 至 4000 字符的研究目标。')
        if mode not in ('auto','skill'):
            raise ValueError('计划模式必须为自动分析或指定 Skill。')
        if not isinstance(file_ids,list) or len(file_ids)!=1:
            raise ValueError('请为本次计划选择一个输入文件。')
        file=self.store.one('SELECT * FROM files WHERE id=? AND session=?',(file_ids[0],session))
        if not file:
            raise ValueError('输入文件不属于当前会话。')
        reason='使用指定的 Skill。'
        engine='local'
        if mode=='auto':
            candidates=[s for s in self.skills.list() if s['installed'] and s['enabled']]
            if not candidates:
                raise ValueError('请先安装并启用一个 Skill。')
            if use_model:
                if not self.model.available:
                    raise ValueError('请先配置模型服务。')
                slug,reason=self.model.route(goal,candidates);engine='model'
            else:
                query=set(tokenize(goal))
                def score(s):
                    terms=set(tokenize(s['name']+' '+' '.join(s.get('tags',[]))+' '+s['slug']))
                    return len(query&terms)
                ranked=sorted(candidates,key=score,reverse=True)
                if score(ranked[0])==0:
                    raise ValueError('目标未匹配到已启用技能，请描述分析类型或指定 Skill。')
                slug=ranked[0]['slug'];reason='研究目标与技能名称、标签匹配。'
        skill=self.skills.get(slug)
        if not skill['installed'] or not skill['enabled']:
            raise ValueError('该 Skill 尚未安装或已停用。')
        defaults={'heatmap':{'scale':'row','max_rows':30},'volcano':{'p_threshold':0.05,'fc_threshold':1}}
        parameters=dict(defaults.get(slug,{}),**(params or {}))
        allowed={'heatmap':{'scale','max_rows'},'volcano':{'p_threshold','fc_threshold'},'tablecheck':set()}
        if slug in allowed and set(parameters)-allowed[slug]:
            raise ValueError('计划包含不支持的参数。')
        if slug=='heatmap' and parameters.get('scale') not in ('row','none'):
            raise ValueError('标准化方式无效。')
        plan={'id':uid(),'session':session,'goal':goal,'mode':mode,'skill':slug,'skillName':skill['name'],
            'version':skill['version'],'skillHash':skill['localSha256'],'engine':engine,'reason':reason,
            'files':[{'id':file['id'],'name':file['name'],'sha256':file['sha256']}],
            'parameters':parameters,'permissions':['read:selected-file','write:task-result'],
            'executable':skill['executable'],'created':now()}
        plan['digest']=hashlib.sha256(canonical(plan).encode()).hexdigest()
        with self.store.connect() as db:
            db.execute("UPDATE plans SET status='superseded' WHERE session=? AND status='pending'",(session,))
            db.execute('INSERT INTO plans VALUES(?,?,?,?,?)',(plan['id'],session,canonical(plan),'pending',plan['created']))
        self.store.message(session,'user',goal)
        return dict(plan,status='pending')

    def execute(self,session,plan_id,digest,approved_files,approved):
        record=self.store.one('SELECT * FROM plans WHERE id=? AND session=?',(plan_id,session))
        if not record:
            raise ValueError('运行计划不存在。')
        plan=json.loads(record['payload'])
        if approved is not True or digest!=plan['digest'] or sorted(approved_files)!=sorted(f['id'] for f in plan['files']):
            raise ValueError('请确认当前计划和完整的文件权限范围。')
        skill=self.skills.get(plan['skill'])
        if not skill['enabled'] or not skill['installed']:
            raise ValueError('Skill 已停用或卸载，请重新生成计划。')
        if not skill['executable']:
            raise ValueError('该 Skill 仅支持目录与计划管理，未配置本地执行适配器。')
        if skill['version']!=plan['version'] or self.skills.digest(plan['skill'])!=plan['skillHash']:
            raise ValueError('Skill 内容已变化，请重新生成并确认计划。')
        file=self.store.one('SELECT * FROM files WHERE id=? AND session=?',(plan['files'][0]['id'],session))
        if not file or hashlib.sha256(file['content'].encode()).hexdigest()!=plan['files'][0]['sha256']:
            raise ValueError('输入文件已变化，请重新生成计划。')
        claimed=self.store.execute("UPDATE plans SET status='running' WHERE id=? AND status='pending'",(plan_id,))
        if not claimed:
            raise ValueError('该计划已经执行，请通过重跑创建新计划。')
        run={'id':uid(),'session':session,'planId':plan_id,'plan':plan,'created':now(),'status':'completed',
            'logs':[{'at':now(),'message':'计划摘要与文件权限校验通过。'},
                    {'at':now(),'message':'输入文件和 Skill 内容哈希校验通过。'}]}
        try:
            result=analyze(plan['skill'],file['content'],plan['parameters'])
            run.update(result)
            run['logs'].append({'at':now(),'message':'分析完成，结果和参数已保存。'})
        except (ValueError,TypeError,OverflowError) as exc:
            run.update(status='failed',error=str(exc),artifacts=[],summary={})
            run['logs'].append({'at':now(),'message':str(exc)})
        except Exception:
            run.update(status='failed',error='执行发生内部错误，请检查服务日志。',artifacts=[],summary={})
        run['finished']=now()
        with self.store.connect() as db:
            db.execute('INSERT INTO runs VALUES(?,?,?,?,?)',(run['id'],session,plan_id,canonical(run),run['created']))
            db.execute('UPDATE plans SET status=? WHERE id=?',(run['status'],plan_id))
        return run

    def rerun(self,session,run_id):
        record=self.store.one('SELECT payload FROM runs WHERE id=? AND session=?',(run_id,session))
        if not record:
            raise ValueError('运行记录不存在。')
        plan=json.loads(record['payload'])['plan']
        return self.plan(session,plan['goal'],'skill',[f['id'] for f in plan['files']],plan['skill'],plan['parameters'])

    def chat(self,session,goal,documents,use_model=False):
        self.store.session(session)
        if not goal.strip() or len(goal)>4000:
            raise ValueError('请输入 1 至 4000 字符的问题。')
        hits=self.knowledge.search(session,goal,documents)
        if use_model:
            if not self.model.available:
                raise ValueError('请先配置模型服务。')
            history=self.store.rows('SELECT role,content FROM messages WHERE session=? ORDER BY created',(session,))
            answer=self.model.chat(goal,'\n\n'.join('['+h['name']+']\n'+h['context'] for h in hits),history)
            engine='model'
        else:
            answer='\n\n'.join('['+h['name']+']\n'+h['text'] for h in hits) if hits else '当前知识库没有匹配内容。可以添加研究笔记，或切换到自动分析处理数据文件。'
            engine='keyword'
        self.store.message(session,'user',goal)
        self.store.message(session,'assistant',answer)
        return {'answer':answer,'citations':hits,'engine':engine}
