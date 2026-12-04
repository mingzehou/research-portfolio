export type Session = { id: string; title: string; created: string };
export type WorkspaceFile = { id: string; name: string; sha256: string };
export type Skill = {
  slug: string; name: string; description: string; version: string; category: string;
  tags: string[]; inputFormats: string[]; installed: boolean; enabled: boolean; executable: boolean;
  preview: string | null; localSha256: string;
  dependencies: { runtime?: { name: string; version: string }; packages?: { name: string; version: string }[] };
  permissions: { network?: boolean; filesystem?: { read: string[]; write: string[] }; process?: string[] };
  inputContract: { guide?: { title: string; description: string; tips: string[] }; examples?: { path: string; label: string }[] };
  actions: { name: string; description: string; parameters: string }[];
};
export type Plan = {
  id: string; session: string; goal: string; skill: string; skillName: string; version: string;
  files: WorkspaceFile[]; digest: string; skillHash: string; reason: string; engine: string;
  permissions: string[]; parameters: Record<string, string | number>; executable: boolean;
  pipeline?: { slug: string; name: string; version: string; skillHash: string; parameters: Record<string, string | number> }[];
  routing?: { method: string; selected: string; candidates: { slug: string; name: string; score: number; matched_terms: string[]; input_compatible: boolean; reason?: string }[] };
  status: string; created: string;
};
export type Artifact = { name: string; type: string; content: string };
export type Run = {
  id: string; planId: string; plan: Plan; status: string; created: string; finished: string;
  summary: { message?: string; rows?: number; columns?: number; missing?: number; duplicateIds?: number };
  artifacts: Artifact[]; logs: { at: string; message: string }[]; error?: string;
};
export type Document = { id: string; name: string; sha256: string; created: string };
export type Workspace = {
  files: WorkspaceFile[]; plans: Plan[]; runs: Run[]; documents: Document[];
  messages: { role: string; content: string; created: string }[];
};
export type Health = { model: boolean; embedding: boolean; status: string };
