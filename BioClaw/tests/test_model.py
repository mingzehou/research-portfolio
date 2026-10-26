import unittest
from services.api.model import Model


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model=Model()
        self.model.key='test-only'
        self.model.model='test-model'
        self.skills=[{'slug':'heatmap','name':'Heatmap','description':'Expression matrix'}]

    def response(self,name='propose_skill',args='{"slug":"heatmap","reason":"Matrix visualization"}'):
        return {'choices':[{'message':{'tool_calls':[{'function':{'name':name,'arguments':args}}]}}]}

    def test_tool_call_uses_catalog_enum(self):
        bodies=[]
        self.model.request=lambda endpoint,body:(bodies.append(body) or self.response())
        slug,reason=self.model.route('draw heatmap',self.skills)
        self.assertEqual(slug,'heatmap')
        self.assertEqual(bodies[0]['tools'][0]['function']['parameters']['properties']['slug']['enum'],['heatmap'])
        self.assertTrue(reason)

    def test_unknown_skill_and_function_rejected(self):
        for response in (self.response(name='execute_shell'),self.response(args='{"slug":"unknown","reason":"bad"}'),self.response(args='invalid-json')):
            with self.subTest(response=response):
                self.model.request=lambda endpoint,body:response
                with self.assertRaises(ValueError):self.model.route('goal',self.skills)

    def test_chat_context_and_history_are_bounded(self):
        bodies=[]
        self.model.request=lambda endpoint,body:(bodies.append(body) or {'choices':[{'message':{'content':'Answer'}}]})
        history=[{'role':'user','content':str(i)} for i in range(20)]
        self.assertEqual(self.model.chat('question','[note] context',history),'Answer')
        self.assertEqual(len(bodies[0]['messages']),10)
        self.assertIn('[note] context',bodies[0]['messages'][-1]['content'])

    def test_embeddings_sorted_and_count_validated(self):
        self.model.embedding_model='embed-test'
        self.model.request=lambda endpoint,body:{'data':[{'index':1,'embedding':[0,1]},{'index':0,'embedding':[1,0]}]}
        self.assertEqual(self.model.embeddings(['a','b']),[[1,0],[0,1]])
        with self.assertRaises(ValueError):self.model.embeddings(['a'])


if __name__=='__main__':unittest.main()
