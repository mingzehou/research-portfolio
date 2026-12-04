"""Small, provenance-first GraphRAG pipeline for the HDAL-Mind research demo."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Edge:
    source: str
    relation: str
    target: str
    evidence_document: str
    evidence_text: str


class MedicalKnowledgeGraph:
    """Starter graph seeded only from the workbench's attributed summaries."""
    def __init__(self) -> None:
        self.edges = [
            Edge("brain MRI", "contributes_to_assessment_of", "intracranial lesion", "nci-cns-mri",
                 "MRI contributes detailed imaging, but imaging is only one part of CNS tumor evaluation."),
            Edge("intracranial lesion", "requires_differential_assessment", "primary CNS tumor", "nci-cns-evaluation",
                 "CNS lesion assessment combines history, neurological examination and imaging."),
            Edge("intracranial lesion", "requires_differential_assessment", "metastatic lesion", "nci-cns-evaluation",
                 "A brain lesion should not be presumed metastatic solely from a cancer history."),
            Edge("intracranial lesion", "may_require_confirmation_by", "histopathology", "nci-cns-mri",
                 "Histology/biopsy may be part of evaluation; a mask cannot determine tumor type or grade."),
            Edge("brain MRI", "should_use_comparable_protocol_for_follow_up", "serial MRI assessment", "rano20-imaging-summary-2024",
                 "RANO 2.0 review recommends consistent baseline and follow-up MRI acquisition when possible."),
            Edge("serial MRI assessment", "requires_context_of", "treatment timing and clinical status", "rano20-neuroradiology-2024",
                 "Interpretation depends on the selected baseline, treatment history, confirmation scans, neurological status, and corticosteroid use."),
            Edge("serial MRI assessment", "may_measure", "enhancing and non-enhancing tumor burden", "rano20-imaging-summary-2024",
                 "RANO 2.0 permits defined two-dimensional measures or volumetric segmentation; apply tumor-type-specific rules consistently."),
            Edge("serial MRI assessment", "evaluates", "new or enlarging enhancement", "rano20-imaging-summary-2024",
                 "New enhancement must be interpreted against the selected baseline, treatment timeline and comparable MRI protocol."),
            Edge("new or enlarging enhancement", "may_represent", "pseudoprogression", "rano20-neuroradiology-2024",
                 "Early post-radiotherapy enhancement can reflect treatment effect; clinical status and confirmatory imaging may be relevant."),
            Edge("volumetric segmentation", "supports_reproducible_measurement_of", "tumor burden", "rano20-neuroradiology-2024",
                 "Volumetric segmentation can support longitudinal tumor-burden measurement, subject to scan comparability and contour review."),
            Edge("early post-radiotherapy enhancement", "may_represent", "pseudoprogression", "rano20-imaging-summary-2024",
                 "Progression-like enhancement within 12 weeks after radiotherapy may require confirmation; treatment effect can mimic progression."),
            Edge("glioma diagnosis", "integrates", "histology and molecular markers", "eano-adult-diffuse-glioma-2021",
                 "EANO diagnostic guidance combines imaging, tissue diagnosis, and molecular markers in multidisciplinary assessment."),
            Edge("CNS WHO classification", "uses", "integrated histomolecular diagnosis", "who-cns5-neuroradiology-2022",
                 "WHO CNS5 integrates site, histopathology, and applicable molecular information; MRI alone does not establish the entity or grade."),
            Edge("WT", "is_segmentation_region", "whole tumor region", "msd-brats-regions",
                 "WT/TC/ET are research segmentation region labels; verify dataset/version definitions."),
            Edge("TC", "is_segmentation_region", "tumor core region", "msd-brats-regions",
                 "WT/TC/ET are research segmentation region labels; verify dataset/version definitions."),
            Edge("ET", "is_segmentation_region", "enhancing tumor region", "msd-brats-regions",
                 "WT/TC/ET are research segmentation region labels; verify dataset/version definitions."),
            Edge("segmentation metrics", "do_not_establish", "clinical diagnosis", "msd-brats-regions",
                 "Research segmentation outputs and metrics do not establish clinical diagnosis or performance."),
            Edge("segmentation metrics", "require_problem_aware_validation", "complementary metrics and defined validation data", "metrics-reloaded-image-validation-2024",
                 "Metrics Reloaded recommends matching metrics to the biomedical question and considering target size, class balance, reference uncertainty, resolution, and aggregation."),
        ]

    @staticmethod
    def _key(value: str) -> str:
        return value.casefold()

    def expand(self, seeds: list[str], max_hops: int = 3) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        frontier = {self._key(seed) for seed in seeds}
        seen_nodes = set(frontier)
        selected: list[dict[str, Any]] = []
        trace: list[dict[str, str]] = []
        for hop in range(1, max_hops + 1):
            next_frontier: set[str] = set()
            for edge in self.edges:
                source, target = self._key(edge.source), self._key(edge.target)
                if source not in frontier:
                    continue
                row = {"source": edge.source, "relation": edge.relation, "target": edge.target,
                       "evidence_document": edge.evidence_document, "evidence_text": edge.evidence_text,
                       "hop": hop}
                if row not in selected:
                    selected.append(row)
                    trace.append({"from": edge.source, "relation": edge.relation, "to": edge.target,
                                  "evidence_document": edge.evidence_document, "hop": hop})
                if target not in seen_nodes:
                    next_frontier.add(target)
                    seen_nodes.add(target)
            frontier = next_frontier
            if not frontier:
                break
        return selected, trace


class GraphRAG:
    def __init__(self, retrieve: Callable[[str, int], list[dict[str, Any]]], graph: MedicalKnowledgeGraph | None = None) -> None:
        self.retrieve = retrieve
        self.graph = graph or MedicalKnowledgeGraph()

    def reason(self, context: dict[str, Any]) -> dict[str, Any]:
        segmentation = context.get("segmentation", {})
        measurements = context.get("measurements", {})
        regions = measurements.get("regions", segmentation.get("regions", {}))
        seeds = ["brain MRI", "segmentation metrics", "volumetric segmentation", "glioma diagnosis"]
        seeds.extend(name for name, item in regions.items() if int(item.get("positive_voxels", 0)) > 0)
        edges, trace = self.graph.expand(seeds, max_hops=3)

        query = ("脑 MRI 胶质瘤 影像随访 MRI序列 基线 放疗后 进展 假性进展 RANO 2.0 "
                 "肿瘤体积测量 分割 组织病理 分子标志物 WHO CNS5 原发中枢神经系统肿瘤 转移瘤 WT TC ET ")
        query += " ".join(seeds)
        retrieved = self.retrieve(query, 8)
        evidence: dict[str, dict[str, Any]] = {}
        for edge in edges:
            document_id = edge["evidence_document"]
            evidence.setdefault(document_id, {"document_id": document_id, "graph_context": []})["graph_context"].append(edge["evidence_text"])
        for item in retrieved:
            evidence.setdefault(item["document_id"], {"document_id": item["document_id"], "graph_context": []}).update(item)
        citations = list(evidence.values())
        return {
            "query": query,
            "max_hops": 3,
            "seed_entities": seeds,
            "edges": edges,
            "reasoning_trace": trace,
            "evidence": citations,
            "retrieval_method": "local BM25 + hashing-vector RRF + attributed 3-hop graph expansion",
            "limitations": [
                "Starter knowledge graph is a small, curated research graph, not a comprehensive clinical ontology.",
                "Graph relations retrieve context; they do not establish a patient diagnosis or rank disease probabilities.",
                "Imported sources require clinician review and source/version verification.",
            ],
        }
