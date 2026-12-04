import unittest

from services.agent.governance import GovernancePolicy
from services.agent.runtime import ToolPolicyError, ToolRegistry, ToolSpec


class GovernanceTests(unittest.TestCase):
    def test_policy_exposes_core_clinical_ethics_principles(self):
        keys = {item["id"] for item in GovernancePolicy.principles()}
        self.assertTrue({"autonomy", "beneficence", "nonmaleficence", "justice", "privacy", "accountability"}.issubset(keys))

    def test_final_diagnosis_tool_is_prohibited_even_when_approved(self):
        registry = ToolRegistry()
        registry.register(ToolSpec("diagnosis.finalize", "Finalize a diagnosis", {"type": "object", "properties": {}, "additionalProperties": False}, lambda *_: {"ok": True}))
        with self.assertRaises(ToolPolicyError):
            registry.execute("diagnosis.finalize", {}, allowlist={"diagnosis.finalize"}, context={}, approved=True, allow_external=True)

    def test_policy_prompt_describes_human_review_and_evidence_limits(self):
        prompt = GovernancePolicy.system_prompt()
        self.assertIn("人工复核", prompt)
        self.assertIn("证据", prompt)
        self.assertIn("自动诊断", prompt)


if __name__ == "__main__":
    unittest.main()
