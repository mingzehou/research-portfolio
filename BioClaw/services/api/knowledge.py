"""Session-scoped parent/child retrieval with optional semantic vectors."""
import hashlib
import json
import math
import re
from collections import Counter
from .store import uid, now


def tokenize(text):
    words = re.findall(r'[a-z0-9_]+', text.lower())
    chinese = re.findall(r'[\u4e00-\u9fff]+', text)
    return words + [s for s in chinese if len(s)==1] + [s[i:i+2] for s in chinese for i in range(len(s)-1)]


def cosine(left, right):
    if len(left) != len(right) or not left:
        return 0.0
    denom = math.sqrt(sum(x*x for x in left)*sum(x*x for x in right))
    return sum(a*b for a,b in zip(left,right))/denom if denom else 0.0


class Knowledge:
    def __init__(self, store, model):
        self.store, self.model = store, model

    def index(self, session, name, content):
        self.store.session(session)
        if not name.strip() or not content.strip():
            raise ValueError('文档名称和正文不能为空。')
        if len(content) > 200000:
            raise ValueError('单篇知识文档最多 200,000 字符。')
        digest = hashlib.sha256(content.encode()).hexdigest()
        old = self.store.one('SELECT * FROM documents WHERE session=? AND name=?', (session,name))
        model_name = self.model.embedding_model if self.model.key else ''
        if old and old['sha256'] == digest:
            versions = self.store.rows('SELECT DISTINCT model FROM chunks WHERE document=?', (old['id'],))
            if all(row['model'] == model_name for row in versions):
                return {'id': old['id'], 'changed': False}
        parents = [content[i:i+1200] for i in range(0,len(content),1000)]
        chunks = [(parent, parent[i:i+360]) for parent in parents for i in range(0,len(parent),300)]
        vectors = self.model.embeddings([child for _,child in chunks])
        doc_id = old['id'] if old else uid()
        with self.store.connect() as db:
            db.execute('DELETE FROM chunks WHERE document=?', (doc_id,))
            db.execute('INSERT OR REPLACE INTO documents VALUES(?,?,?,?,?,?)', (doc_id,session,name,digest,content,now()))
            db.executemany('INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?)', [
                (uid(),doc_id,session,parent,child,json.dumps(tokenize(child)),
                 json.dumps(vectors[i]) if vectors else None,model_name)
                for i,(parent,child) in enumerate(chunks)])
        return {'id': doc_id, 'changed': True, 'chunks': len(chunks)}

    def search(self, session, query, document_ids=None, limit=4):
        self.store.session(session)
        rows = self.store.rows('''SELECT c.*, d.name FROM chunks c JOIN documents d ON c.document=d.id
            WHERE c.session=?''', (session,))
        if document_ids is not None:
            rows = [row for row in rows if row['document'] in document_ids]
        if not query.strip() or not rows:
            return []
        query_terms = set(tokenize(query))
        terms = [Counter(json.loads(row['tokens'])) for row in rows]
        n = len(rows)
        avg_len = sum(sum(t.values()) for t in terms)/n or 1
        df = {term: sum(term in tokens for tokens in terms) for term in query_terms}
        lexical = []
        for tokens in terms:
            score = 0
            for term in query_terms:
                freq = tokens.get(term,0)
                if freq:
                    idf = math.log(1+(n-df[term]+0.5)/(df[term]+0.5))
                    score += idf*freq*2.2/(freq+1.2*(0.25+0.75*sum(tokens.values())/avg_len))
            lexical.append(score)
        ranked = sorted(range(n), key=lambda i: lexical[i], reverse=True)
        scores = {i: 1/(60+rank) for rank,i in enumerate(ranked,1) if lexical[i]>0}
        vectors = self.model.embeddings([query]) if any(row['embedding'] and row['model']==self.model.embedding_model for row in rows) else None
        if vectors:
            similarities = {i: cosine(vectors[0],json.loads(row['embedding'])) for i,row in enumerate(rows)
                if row['embedding'] and row['model']==self.model.embedding_model}
            for rank,i in enumerate(sorted(similarities,key=similarities.get,reverse=True),1):
                if similarities[i]>0.15:
                    scores[i] = scores.get(i,0)+1/(60+rank)
        found, seen = [], set()
        for i in sorted(scores,key=scores.get,reverse=True):
            row = rows[i]
            key = (row['document'],row['parent_text'])
            if key in seen:
                continue
            seen.add(key)
            found.append({'document': row['document'], 'name': row['name'], 'text': row['text'],
                'context': row['parent_text'], 'score': round(scores[i],5),
                'retrieval': 'hybrid' if vectors else 'keyword'})
            if len(found)>=limit:
                break
        return found

    def delete(self, session, doc_id):
        with self.store.connect() as db:
            db.execute('DELETE FROM chunks WHERE document=? AND session=?', (doc_id,session))
            db.execute('DELETE FROM documents WHERE id=? AND session=?', (doc_id,session))
