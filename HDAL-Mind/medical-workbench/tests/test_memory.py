import unittest
import sqlite3
import json

from services.agent.memory import VECTORIZER, chunk_text, cosine, create_episode, hybrid_search, review_episode, search_episodes, vectorize
from services.agent.memory_eval import run_memory_benchmark


class MemoryVectorTests(unittest.TestCase):
    def test_chunker_keeps_sentence_boundaries_and_overlap(self):
        text = "第一句交代影像采集方案。第二句描述治疗后的病灶变化。第三句记录复查计划。"
        chunks = chunk_text(text, size=18, overlap=5)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(item) <= 18 for item in chunks))
        self.assertTrue(any(set(chunks[i]) & set(chunks[i + 1]) for i in range(len(chunks) - 1)))

    def test_hash_vectors_are_stable_and_unit_normalized(self):
        first = vectorize("脑 MRI 放疗后假性进展")
        second = vectorize("脑 MRI 放疗后假性进展")
        self.assertEqual(first, second)
        self.assertAlmostEqual(sum(value * value for value in first) ** 0.5, 1.0, places=6)
        self.assertAlmostEqual(cosine(first, second), 1.0, places=6)

    def test_hybrid_search_combines_lexical_and_vector_ranks(self):
        rows = [
            {"id": "protocol", "text": "复查 MRI 应尽量使用可比的采集方案，并记录基线时间。"},
            {"id": "unrelated", "text": "细胞培养液需要定期更换并记录批次。"},
            {"id": "treatment", "text": "放疗后早期强化可能与假性进展有关，需要结合随访和治疗时间判断。"},
        ]
        results = hybrid_search("放疗后强化与假性进展的鉴别", rows, limit=2)
        self.assertEqual(results[0]["id"], "treatment")
        self.assertIn("lexical_rank", results[0])
        self.assertIn("vector_rank", results[0])

    def test_episode_memory_requires_review_and_stays_case_scoped(self):
        db = sqlite3.connect(":memory:")
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE case_memories (
            id TEXT PRIMARY KEY, case_id TEXT NOT NULL, source_run_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL, summary TEXT NOT NULL, citations TEXT NOT NULL,
            vector TEXT NOT NULL, vectorizer TEXT NOT NULL, created_at TEXT NOT NULL,
            reviewed_at TEXT NOT NULL DEFAULT '', review_note TEXT NOT NULL DEFAULT '',
            last_accessed TEXT NOT NULL DEFAULT '', usage_count INTEGER NOT NULL DEFAULT 0
        )""")
        memory = create_episode(db, "case-a", "run-1", "放疗后复查 MRI 应结合治疗时间与影像变化评估假性进展。", [{"id": "source-1"}])
        self.assertEqual(memory["status"], "pending_review")
        self.assertEqual(search_episodes(db, "case-a", "放疗后假性进展"), [])
        review_episode(db, memory["id"], "approved", "已核对来源与病例范围")
        found = search_episodes(db, "case-a", "放疗后假性进展")
        self.assertEqual(found[0]["id"], memory["id"])
        self.assertEqual(search_episodes(db, "case-b", "放疗后假性进展"), [])
        self.assertEqual(found[0]["source_run_id"], "run-1")
        db.close()

    def test_temporal_query_prefers_latest_approved_case_memory(self):
        db = sqlite3.connect(":memory:")
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE case_memories (
            id TEXT PRIMARY KEY, case_id TEXT NOT NULL, source_run_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL, summary TEXT NOT NULL, citations TEXT NOT NULL,
            vector TEXT NOT NULL, vectorizer TEXT NOT NULL, created_at TEXT NOT NULL,
            reviewed_at TEXT NOT NULL DEFAULT '', review_note TEXT NOT NULL DEFAULT '',
            last_accessed TEXT NOT NULL DEFAULT '', usage_count INTEGER NOT NULL DEFAULT 0
        )""")
        for identifier, date, summary in (
            ("old", "2025-01-01T00:00:00+00:00", "随访记录 MRI 显示病灶稳定，继续观察。"),
            ("new", "2026-01-01T00:00:00+00:00", "随访记录 MRI 显示病灶缩小，建议按计划复查。"),
        ):
            db.execute("INSERT INTO case_memories(id,case_id,source_run_id,status,summary,citations,vector,vectorizer,created_at,reviewed_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (identifier, "case-a", "run-"+identifier, "approved", summary, "[]", json.dumps(vectorize(summary)), VECTORIZER, date, date))
        results = search_episodes(db, "case-a", "最近一次随访记录 MRI", 2)
        self.assertEqual(results[0]["id"], "new")
        db.close()

    def test_memory_benchmark_covers_recall_update_abstention_and_case_scope(self):
        report = run_memory_benchmark()
        self.assertEqual(report["case_count"], 5)
        self.assertEqual(report["passed"], 5)
        self.assertEqual(report["metrics"]["recall_at_3"], 1.0)
        self.assertEqual(report["metrics"]["temporal_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
