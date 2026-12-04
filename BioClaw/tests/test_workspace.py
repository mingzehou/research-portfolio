import base64
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from services.api.server import Application
from services.api.analysis import analyze,read_table
from services.api.knowledge import cosine


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.app=Application(self.temp.name)
        self.app.model.key=''
        self.session=self.app.store.rows('SELECT id FROM sessions')[0]['id']

    def tearDown(self):
        self.temp.cleanup()

    def plan(self,slug='heatmap',content='gene,A,B\ng1,1,2\ng2,4,4\n',params=None):
        file=self.app.agent.upload(self.session,'test.csv',content)
        return self.app.agent.plan(self.session,'分析数据','skill',[file['id']],slug,params)

    def execute(self,plan,**changes):
        args={'session':self.session,'plan_id':plan['id'],'digest':plan['digest'],
            'approved_files':[f['id'] for f in plan['files']],'approved':True}
        args.update(changes)
        return self.app.agent.execute(**args)

    def test_three_real_examples_complete(self):
        for slug in ('heatmap','tablecheck','volcano'):
            with self.subTest(slug=slug):
                file=self.app.agent.example(self.session,slug)
                plan=self.app.agent.plan(self.session,slug,'skill',[file['id']],slug)
                run=self.execute(plan)
                self.assertEqual(run['status'],'completed',run.get('error'))
                self.assertTrue(run['artifacts'])
                self.assertGreater(run['summary']['rows'],0)

    def test_explicit_approval_is_required(self):
        plan=self.plan()
        for changes in ({'approved':False},{'approved_files':[]},{'digest':'stale'}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.execute(plan,**changes)
        self.assertEqual(self.app.store.snapshot(self.session)['runs'],[])

    def test_cross_session_file_and_plan_are_rejected(self):
        plan=self.plan()
        other=self.app.store.create_session()['id']
        with self.assertRaises(ValueError):self.app.agent.plan(other,'heatmap','skill',[plan['files'][0]['id']],'heatmap')
        with self.assertRaises(ValueError):self.execute(plan,session=other)

    def test_file_content_change_invalidates_plan(self):
        plan=self.plan()
        self.app.store.execute('UPDATE files SET content=? WHERE id=?',('modified',plan['files'][0]['id']))
        with self.assertRaisesRegex(ValueError,'输入文件'):self.execute(plan)

    def test_disabled_skill_invalidates_plan(self):
        plan=self.plan()
        self.app.skills.set_state('heatmap','disable')
        with self.assertRaisesRegex(ValueError,'停用'):self.execute(plan)

    def test_digest_change_invalidates_plan(self):
        plan=self.plan()
        self.app.skills.digest=lambda slug:'modified'
        with self.assertRaisesRegex(ValueError,'内容已变化'):self.execute(plan)

    def test_concurrent_execution_only_runs_once(self):
        plan=self.plan()
        def run():
            try:return self.execute(plan)['status']
            except ValueError:return 'rejected'
        with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(lambda _:run(),range(2)))
        self.assertEqual(sorted(results),['completed','rejected'])
        self.assertEqual(len(self.app.store.snapshot(self.session)['runs']),1)

    def test_rerun_creates_new_pending_plan_with_same_parameters(self):
        plan=self.plan(params={'scale':'none','max_rows':1})
        run=self.execute(plan)
        repeated=self.app.agent.rerun(self.session,run['id'])
        self.assertNotEqual(repeated['id'],plan['id'])
        self.assertEqual(repeated['parameters'],plan['parameters'])
        self.assertEqual(repeated['status'],'pending')
        self.assertEqual(len(self.app.store.snapshot(self.session)['runs']),1)

    def test_failed_analysis_is_persisted(self):
        run=self.execute(self.plan(content='gene,A,B\ng1,missing,2'))
        self.assertEqual(run['status'],'failed')
        self.assertIn('非数值',run['error'])
        self.assertEqual(self.app.store.snapshot(self.session)['runs'][0]['id'],run['id'])

    def test_unknown_parameters_rejected(self):
        with self.assertRaises(ValueError):self.plan(params={'shell':'echo bad'})

    def test_keyword_routing(self):
        file=self.app.agent.example(self.session,'volcano')
        plan=self.app.agent.plan(self.session,'绘制火山图','auto',[file['id']])
        self.assertEqual(plan['skill'],'volcano')
        self.assertEqual(plan['engine'],'local')

    def test_external_skill_is_not_executed(self):
        self.app.skills.set_state('pca','install')
        self.app.skills.set_state('pca','enable')
        plan=self.plan(slug='pca')
        self.assertFalse(plan['executable'])
        with self.assertRaisesRegex(ValueError,'适配器'):self.execute(plan)

    def test_rag_incremental_index_and_session_isolation(self):
        text='热图逐行标准化使用均值和标准差。样本名称位于表头。'
        first=self.app.knowledge.index(self.session,'方法',text)
        second=self.app.knowledge.index(self.session,'方法',text)
        self.assertTrue(first['changed']);self.assertFalse(second['changed'])
        self.assertEqual(first['id'],second['id'])
        hits=self.app.knowledge.search(self.session,'热图标准化')
        self.assertEqual(hits[0]['name'],'方法')
        self.assertEqual(hits[0]['retrieval'],'keyword')
        other=self.app.store.create_session()['id']
        self.assertEqual(self.app.knowledge.search(other,'热图'),[])
        self.assertEqual(self.app.knowledge.search(self.session,'热图',[]),[])
        self.app.knowledge.index(self.session,'方法','火山图使用差异分析结果。')
        self.assertEqual(self.app.knowledge.search(self.session,'热图标准化'),[])
        self.assertTrue(self.app.knowledge.search(self.session,'火山图'))
        self.app.knowledge.delete(self.session,first['id'])
        self.assertEqual(self.app.knowledge.search(self.session,'火山图'),[])

    def test_semantic_retrieval_with_configured_provider(self):
        model=self.app.model
        model.key='test';model.embedding_model='unit-test'
        model.embeddings=lambda texts:[[1.0,0.0] for _ in texts]
        self.app.knowledge.index(self.session,'protocol','Normalized expression matrix')
        hits=self.app.knowledge.search(self.session,'标准化')
        self.assertEqual(hits[0]['retrieval'],'hybrid')
        self.assertEqual(cosine([1,0],[1,0]),1)

    def test_chat_uses_only_selected_documents(self):
        doc=self.app.knowledge.index(self.session,'笔记','热图使用逐行标准化。')
        response=self.app.agent.chat(self.session,'热图',[doc['id']])
        self.assertIn('[笔记]',response['answer'])
        self.assertEqual(response['engine'],'keyword')
        response=self.app.agent.chat(self.session,'热图',[])
        self.assertEqual(response['citations'],[])

    def package(self,extra=None):
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w') as archive:
            archive.writestr('manifest.json',json.dumps({'slug':'custom-demo','name':'Demo','description':'Test','version':'1.0.0'}))
            archive.writestr('SKILL.md','# Demo')
            archive.writestr('run.py','raise RuntimeError("must not execute")')
            if extra:archive.writestr(extra,'blocked')
        raw=buffer.getvalue()
        return base64.b64encode(raw).decode(),hashlib.sha256(raw).hexdigest()

    def test_import_checks_hash_and_defaults_to_disabled(self):
        encoded,digest=self.package()
        with self.assertRaisesRegex(ValueError,'SHA-256'):self.app.skills.import_zip(encoded,'bad')
        skill=self.app.skills.import_zip(encoded,digest)
        self.assertTrue(skill['installed']);self.assertFalse(skill['enabled']);self.assertFalse(skill['executable'])
        self.app.skills.set_state('custom-demo','enable')
        self.assertTrue(self.app.skills.get('custom-demo')['enabled'])
        self.app.skills.set_state('custom-demo','uninstall')
        self.assertFalse(any(s['slug']=='custom-demo' for s in self.app.skills.list()))

    def test_skill_quality_report_checks_manifest_actions_and_examples(self):
        report=self.app.skills.evaluate('tablecheck')
        self.assertGreaterEqual(report['score'],80)
        self.assertEqual(report['grade'],'ready')
        self.assertIn('action-schema', {item['id'] for item in report['checks']})
        self.assertIn('example-files', {item['id'] for item in report['checks']})

    def test_skill_scaffold_creates_importable_standard_package(self):
        result=self.app.post('/api/skills/scaffold',{'slug':'variant-review','name':'Variant Review',
            'description':'Compare variant calls with a curated review checklist.','category':'变异分析',
            'inputFormats':['.vcf','.tsv']})
        raw=base64.b64decode(result['content'])
        self.assertEqual(hashlib.sha256(raw).hexdigest(),result['sha256'])
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            manifest=json.loads(archive.read('variant-review/manifest.json'))
            guide=archive.read('variant-review/SKILL.md').decode()
            self.assertEqual(manifest['slug'],'variant-review')
            self.assertTrue(guide.startswith('---\nname: variant-review\n'))
            self.assertIn('variant-review/schemas/input.schema.json',archive.namelist())
            self.assertIn('variant-review/tests/cases.json',archive.namelist())
        imported=self.app.skills.import_zip(result['content'],result['sha256'])
        self.assertFalse(imported['enabled'])
        report=self.app.skills.evaluate('variant-review')
        check=next(item for item in report['checks'] if item['id']=='agentskills-format')
        self.assertEqual(check['status'],'pass')
        self.assertEqual(report['grade'],'ready')

    def test_skill_scaffold_rejects_builtin_slug_and_invalid_name(self):
        with self.assertRaisesRegex(ValueError,'slug'):
            self.app.post('/api/skills/scaffold',{'slug':'heatmap','name':'New Skill','description':'A valid description'})
        with self.assertRaisesRegex(ValueError,'slug'):
            self.app.post('/api/skills/scaffold',{'slug':'Upper Case','name':'New Skill','description':'A valid description'})
    def test_lifecycle_history_records_version_and_state_changes(self):
        self.app.skills.set_state('heatmap','install')
        self.app.skills.set_state('heatmap','enable')
        self.app.skills.set_state('heatmap','disable')
        history=self.app.skills.history('heatmap')
        self.assertEqual([item['event'] for item in history[:3]],['disable','enable','install'])
        self.assertTrue(all(item['version']==self.app.skills.get('heatmap')['version'] for item in history))

    def test_router_returns_ranked_skill_reasons_and_input_compatibility(self):
        file=self.app.agent.example(self.session,'volcano')
        plan=self.app.agent.plan(self.session,'绘制火山图','auto',[file['id']])
        self.assertEqual(plan['routing']['selected'],'volcano')
        candidate=next(item for item in plan['routing']['candidates'] if item['slug']=='volcano')
        self.assertTrue(candidate['input_compatible'])
        self.assertTrue(candidate['matched_terms'])

    def test_explicit_skill_composition_runs_each_approved_step(self):
        content='gene,log2FC,padj\nGeneA,2.0,0.01\nGeneB,-1.8,0.02\nGeneC,0.1,0.8\n'
        file=self.app.agent.upload(self.session,'differential.csv',content)
        plan=self.app.agent.plan(self.session,'先检查表格，再绘制火山图','compose',[file['id']],skill_chain=['tablecheck','volcano'])
        self.assertEqual([item['slug'] for item in plan['pipeline']],['tablecheck','volcano'])
        run=self.execute(plan)
        self.assertEqual(run['status'],'completed',run.get('error'))
        self.assertEqual([item['slug'] for item in run['steps']],['tablecheck','volcano'])
        self.assertTrue(all(item['status']=='completed' for item in run['steps']))

    def test_skill_composition_resolves_declared_conflicts(self):
        content='gene,log2FC,padj\nGeneA,2.0,0.01\nGeneB,-1.8,0.02\n'
        file=self.app.agent.upload(self.session,'differential.csv',content)
        get=self.app.skills.get
        def conflict(slug):
            item=get(slug)
            if slug=='volcano':item=dict(item,conflicts=['tablecheck'])
            return item
        self.app.skills.get=conflict
        with self.assertRaisesRegex(ValueError,'冲突'):
            self.app.agent.plan(self.session,'检查并绘图','compose',[file['id']],skill_chain=['tablecheck','volcano'])

    def test_zip_traversal_is_rejected(self):
        for path in ('../escape.py','/abs.py','C:/escape.py'):
            encoded,digest=self.package(path)
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,'路径'):self.app.skills.import_zip(encoded,digest)

    def test_workspace_survives_restart(self):
        run=self.execute(self.plan())
        reopened=Application(self.temp.name)
        self.assertEqual(reopened.store.snapshot(self.session)['runs'][0]['id'],run['id'])


class AnalysisTests(unittest.TestCase):
    def test_heatmap_population_zscore_and_constant_row(self):
        result=analyze('heatmap','gene,A,B\ng1,1,3\ng2,2,2',{'scale':'row'})
        matrix=next(a['content'] for a in result['artifacts'] if a['type']=='text/csv')
        self.assertIn('g1,-1.0,1.0',matrix)
        self.assertIn('g2,0,0',matrix)

    def test_volcano_threshold_classification(self):
        result=analyze('volcano','gene,log2FC,padj\na,2,0.01\nb,-2,0.02\nc,0.1,0.2',{})
        self.assertEqual(result['summary']['up'],1)
        self.assertEqual(result['summary']['down'],1)
        self.assertEqual(result['summary']['neutral'],1)

    def test_invalid_probability_rejected(self):
        with self.assertRaises(ValueError):analyze('volcano','gene,log2FC,padj\na,1,2',{})

    def test_malformed_csv_and_duplicate_headers(self):
        for content in ('gene,A,A\na,1,2','gene,A\na,1,2','onlyone'):
            with self.subTest(content=content),self.assertRaises(ValueError):read_table(content)

    def test_tsv_and_quoted_csv(self):
        self.assertEqual(read_table('gene\tA\nx\t1')[1],[['x','1']])
        self.assertEqual(read_table('gene,A\n"a,b",2')[1],[['a,b','2']])

    def test_svg_escapes_labels_and_csv_protects_formulas(self):
        result=analyze('heatmap','gene,A,B\n<script>,1,2\n=SUM(1),2,3',{})
        svg=next(a['content'] for a in result['artifacts'] if a['type']=='image/svg+xml')
        self.assertNotIn('<script>',svg)
        csv=next(a['content'] for a in result['artifacts'] if a['type']=='text/csv')
        self.assertIn("'=SUM(1)",csv)


if __name__=='__main__':unittest.main()
