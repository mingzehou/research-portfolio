import unittest

from services.agent.runtime import ToolPolicyError
from services.agent.medical_tools import build_medical_registry


class MedicalToolTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.registry = build_medical_registry({
            "get_case": lambda case_id: {"id": case_id, "clinical_note": "study note"},
            "search_knowledge": lambda query, limit: [{"document_id": "nci-doc", "title": "NCI", "source": "NCI", "source_url": "https://example.org/nci", "text": query}],
            "search_case_memory": lambda case_id, query, limit: self.calls.append(("memory", case_id, query, limit)) or [{"id": "mem-1", "source_run_id": "run-1", "summary": "reviewed case memory", "citations": [], "reviewed_at": "2026-12-01"}],
            "read_document": lambda attachment: self.calls.append(attachment["id"]) or "document text",
            "inspect_image": lambda attachment, question: self.calls.append((attachment["id"], question)) or "image description draft",
        })
        self.context = {
            "case_id": "case-1",
            "selected_attachments": {
                "doc-1": {"id": "doc-1", "kind": "document", "name": "note.txt"},
                "img-1": {"id": "img-1", "kind": "image", "name": "scan.png"},
            },
            "evidence_ledger": {},
        }

    def execute(self, name, args, *, external=False):
        return self.registry.execute(name, args, allowlist={name}, context=self.context, approved=True, allow_external=external)

    def test_knowledge_tool_retains_stable_source_provenance(self):
        result = self.execute("knowledge.search", {"query": "tumor", "limit": 3})
        self.assertEqual(result["results"][0]["source_url"], "https://example.org/nci")
        self.assertTrue(result["results"][0]["ref_id"].startswith("kb:nci-doc:"))
        self.assertIn(result["results"][0]["ref_id"], self.context["evidence_ledger"])

    def test_document_tool_cannot_read_unselected_attachment(self):
        with self.assertRaises(ToolPolicyError):
            self.execute("document.extract", {"attachment_id": "att-other"})
        self.assertEqual(self.calls, [])

    def test_image_tool_is_external_and_scoped_to_selected_image(self):
        with self.assertRaises(ToolPolicyError):
            self.execute("image.inspect", {"attachment_id": "img-1", "question": "describe"}, external=False)
        result = self.execute("image.inspect", {"attachment_id": "img-1", "question": "describe"}, external=True)
        self.assertEqual(result["draft"], "image description draft")
        self.assertEqual(self.calls, [("img-1", "describe")])

    def test_case_tool_uses_server_scoped_case_id(self):
        result = self.execute("case.read", {})
        self.assertEqual(result["id"], "case-1")
        self.assertEqual(result["clinical_note"], "study note")

    def test_memory_search_is_case_scoped_and_citation_ready(self):
        result = self.execute("memory.search", {"query": "MRI follow up", "limit": 2})
        self.assertEqual(self.calls[0], ("memory", "case-1", "MRI follow up", 2))
        memory = result["results"][0]
        self.assertEqual(memory["ref_id"], "mem:mem-1")
        self.assertIn(memory["ref_id"], self.context["memory_ledger"])
        self.assertEqual(result["scope"], "current-case-only")


if __name__ == "__main__":
    unittest.main()
