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

    @staticmethod
    def _input_format(name):
        suffixes = Path(name.lower()).suffixes
        if len(suffixes) >= 2 and suffixes[-1] == '.gz':
            return ''.join(suffixes[-2:]).lstrip('.')
        return suffixes[-1].lstrip('.') if suffixes else ''

    def _rank_skills(self, goal, candidates, file_name):
        query = set(tokenize(goal))
        input_format = self._input_format(file_name)
        ranked = []
        for skill in candidates:
            routing = skill.get('routing', {})
            searchable = ' '.join([skill.get('name', ''), skill.get('description', ''), skill['slug'],
                ' '.join(skill.get('tags', [])), str(routing.get('summary', '')),
                ' '.join(routing.get('keywords', []))])
            terms = set(tokenize(searchable))
            matched = sorted(query & terms)
            formats = {value.lower().lstrip('.') for value in skill.get('inputFormats', [])}
            compatible = not formats or input_format in formats
            ranked.append({'slug': skill['slug'], 'name': skill['name'],
                'score': len(matched) + int(compatible), 'matched_terms': matched[:12],
                'input_format': input_format, 'input_compatible': compatible,
                'reason': ('匹配：' + '、'.join(matched[:6]) if matched else '任务关键词未直接命中') + ('；输入格式兼容' if compatible else '；输入格式不兼容')})
        ranked.sort(key=lambda item: (-item['score'], not item['input_compatible'], item['slug']))
        return ranked

    def plan(self,session,goal,mode,file_ids,slug=None,params=None,use_model=False,skill_chain=None):
        self.store.session(session)
        if not goal.strip() or len(goal)>4000:
            raise ValueError('请输入 1 至 4000 字符的研究目标。')
        if mode not in ('auto','skill','compose'):
            raise ValueError('计划模式必须为自动分析、指定 Skill 或组合 Skill。')
        if not isinstance(file_ids,list) or len(file_ids)!=1:
            raise ValueError('请为本次计划选择一个输入文件。')
        file=self.store.one('SELECT * FROM files WHERE id=? AND session=?',(file_ids[0],session))
        if not file:
            raise ValueError('输入文件不属于当前会话。')
        reason='使用指定的 Skill。'
        engine='local'
        routing={'method':'explicit','selected':None,'candidates':[]}
        pipeline=[]
        if mode=='compose':
            if not isinstance(skill_chain,list) or not 2<=len(skill_chain)<=5 or len(set(skill_chain))!=len(skill_chain):
                raise ValueError('组合计划需要按顺序选择 2 至 5 个不同的 Skill。')
            selected=[]
            for chain_slug in skill_chain:
                item=self.skills.get(chain_slug)
                if not item['installed'] or not item['enabled'] or not item['executable']:
                    raise ValueError(f'{chain_slug} 尚未启用本地执行适配器，不能加入组合计划。')
                supported={value.lower().lstrip('.') for value in item.get('inputFormats',[])}
                file_format=self._input_format(file['name'])
                if supported and file_format not in supported:
                    raise ValueError(f'{item["name"]} 不支持 {file_format or "未知"} 输入格式。')
                selected.append(item)
            selected_slugs={item['slug'] for item in selected}
            for item in selected:
                missing=set(item.get('requires', []))-selected_slugs
                conflicts=set(item.get('conflicts', []))&selected_slugs
                if missing:
                    raise ValueError(f"{item['name']} 还需要加入：{', '.join(sorted(missing))}。")
                if conflicts:
                    raise ValueError(f"{item['name']} 与组合中的 Skill 冲突：{', '.join(sorted(conflicts))}。")
            slug=selected[0]['slug']
            reason='按用户指定顺序执行；各 Skill 读取同一份已批准输入。'
            pipeline=[{'slug':item['slug'],'name':item['name'],'version':item['version'],'skillHash':item['localSha256'],
                'parameters':self._parameters(item['slug'],params if item['slug']==slug else {})} for item in selected]
            routing={'method':'user-ordered-composition','selected':slug,'candidates':[
                {'slug':item['slug'],'name':item['name'],'input_compatible':True,'matched_terms':[],'score':0} for item in selected]}
        elif mode=='auto':
            candidates=[s for s in self.skills.list() if s['installed'] and s['enabled']]
            if not candidates:
                raise ValueError('请先安装并启用一个 Skill。')
            ranked=self._rank_skills(goal,candidates,file['name'])
            matching=[item for item in ranked if item['input_compatible']]
            routing={'method':'model' if use_model else 'metadata-keywords+input-format','selected':None,'candidates':ranked[:5]}
            if use_model:
                if not self.model.available:
                    raise ValueError('请先配置模型服务。')
                eligible=[s for s in candidates if any(row['slug']==s['slug'] for row in matching)]
                slug,reason=self.model.route(goal,eligible);engine='model'
            else:
                if not matching or not matching[0]['matched_terms']:
                    raise ValueError('目标未匹配到已启用技能，请描述分析类型或指定 Skill。')
                slug=matching[0]['slug'];reason=matching[0]['reason']
            routing['selected']=slug
            selected_skill=next(item for item in candidates if item['slug']==slug)
            pipeline=[{'slug':slug,'name':selected_skill['name'],'version':selected_skill['version'],
                'skillHash':selected_skill['localSha256'],'parameters':self._parameters(slug,params or {})}]
        else:
            pipeline=[{'slug':slug,'name':self.skills.get(slug)['name'],'version':self.skills.get(slug)['version'],
                'skillHash':self.skills.get(slug)['localSha256'],'parameters':self._parameters(slug,params or {})}]
        skill=self.skills.get(slug)
        if not skill['installed'] or not skill['enabled']:
            raise ValueError('该 Skill 尚未安装或已停用。')
        parameters=pipeline[0]['parameters']
        if routing['selected'] is None:
            routing['selected']=slug
        plan={'id':uid(),'session':session,'goal':goal,'mode':mode,'skill':slug,'skillName':skill['name'],
            'version':skill['version'],'skillHash':skill['localSha256'],'engine':engine,'reason':reason,
            'pipeline':pipeline,'routing':routing,
            'files':[{'id':file['id'],'name':file['name'],'sha256':file['sha256']}],
            'parameters':parameters,'permissions':['read:selected-file','write:task-result'],
            'executable':skill['executable'],'created':now()}
        plan['digest']=hashlib.sha256(canonical(plan).encode()).hexdigest()
        with self.store.connect() as db:
            db.execute("UPDATE plans SET status='superseded' WHERE session=? AND status='pending'",(session,))
            db.execute('INSERT INTO plans VALUES(?,?,?,?,?)',(plan['id'],session,canonical(plan),'pending',plan['created']))
        self.store.message(session,'user',goal)
        return dict(plan,status='pending')

    @staticmethod
    def _parameters(slug, params):
        defaults={'heatmap':{'scale':'row','max_rows':30},'volcano':{'p_threshold':0.05,'fc_threshold':1}}
        parameters=dict(defaults.get(slug,{}),**(params or {}))
        allowed={'heatmap':{'scale','max_rows'},'volcano':{'p_threshold','fc_threshold'},'tablecheck':set()}
        if slug in allowed and set(parameters)-allowed[slug]:
            raise ValueError(f'{slug} 计划包含不支持的参数。')
        if slug=='heatmap' and parameters.get('scale') not in ('row','none'):
            raise ValueError('标准化方式无效。')
        if slug=='volcano' and not (0 < float(parameters['p_threshold']) <= 1 and float(parameters['fc_threshold']) >= 0):
            raise ValueError('火山图阈值无效。')
        return parameters

    def execute(self,session,plan_id,digest,approved_files,approved):
        record=self.store.one('SELECT * FROM plans WHERE id=? AND session=?',(plan_id,session))
        if not record:
            raise ValueError('运行计划不存在。')
        plan=json.loads(record['payload'])
        if approved is not True or digest!=plan['digest'] or sorted(approved_files)!=sorted(f['id'] for f in plan['files']):
            raise ValueError('请确认当前计划和完整的文件权限范围。')
        pipeline=plan.get('pipeline') or [{'slug':plan['skill'],'name':plan['skillName'],'version':plan['version'],
            'skillHash':plan['skillHash'],'parameters':plan['parameters']}]
        for node in pipeline:
            skill=self.skills.get(node['slug'])
            if not skill['enabled'] or not skill['installed']:
                raise ValueError(f"Skill {node['slug']} 已停用或卸载，请重新生成计划。")
            if not skill['executable']:
                raise ValueError(f"Skill {node['slug']} 未配置本地执行适配器。")
            if skill['version']!=node['version'] or self.skills.digest(node['slug'])!=node['skillHash']:
                raise ValueError(f"Skill {node['slug']} 内容已变化，请重新生成并确认计划。")
        file=self.store.one('SELECT * FROM files WHERE id=? AND session=?',(plan['files'][0]['id'],session))
        if not file or hashlib.sha256(file['content'].encode()).hexdigest()!=plan['files'][0]['sha256']:
            raise ValueError('输入文件已变化，请重新生成计划。')
        claimed=self.store.execute("UPDATE plans SET status='running' WHERE id=? AND status='pending'",(plan_id,))
        if not claimed:
            raise ValueError('该计划已经执行，请通过重跑创建新计划。')
        run={'id':uid(),'session':session,'planId':plan_id,'plan':plan,'created':now(),'status':'completed',
            'logs':[{'at':now(),'message':'计划摘要与文件权限校验通过。'},
                    {'at':now(),'message':'输入文件和 Skill 内容哈希校验通过。'}]}
        step_results=[]
        artifacts=[]
        final_status='completed'
        final_error=''
        for position,node in enumerate(pipeline,1):
            try:
                result=analyze(node['slug'],file['content'],node['parameters'])
                step={'order':position,'slug':node['slug'],'name':node['name'],'status':'completed',
                    'summary':result.get('summary',{}),'parameters':node['parameters']}
                step_results.append(step)
                for artifact in result.get('artifacts',[]):
                    artifacts.append({**artifact,'name':f"{node['slug']}-{artifact.get('name','result')}"})
                run['logs'].append({'at':now(),'message':f"{node['name']} 完成；结果已纳入本次运行记录。"})
            except (ValueError,TypeError,OverflowError) as exc:
                final_status='failed';final_error=str(exc)
                step_results.append({'order':position,'slug':node['slug'],'name':node['name'],'status':'failed','error':final_error})
                run['logs'].append({'at':now(),'message':f"{node['name']} 失败：{final_error}"})
                break
            except Exception:
                final_status='failed';final_error='执行发生内部错误，请检查服务日志。'
                step_results.append({'order':position,'slug':node['slug'],'name':node['name'],'status':'failed','error':final_error})
                run['logs'].append({'at':now(),'message':f"{node['name']} 执行发生内部错误。"})
                break
        summaries=[item.get('summary',{}) for item in step_results if item['status']=='completed']
        run.update(status=final_status,steps=step_results,artifacts=artifacts,
            summary={'message':f"完成 {len(summaries)}/{len(pipeline)} 个 Skill："+'、'.join(item['name'] for item in step_results),
                **(summaries[-1] if summaries else {})})
        if final_error:
            run['error']=final_error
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
        if len(plan.get('pipeline', [])) > 1:
            return self.plan(session,plan['goal'],'compose',[f['id'] for f in plan['files']],skill_chain=[item['slug'] for item in plan['pipeline']])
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
