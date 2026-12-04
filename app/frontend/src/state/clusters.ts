// Naming clusters for people: "Mostly benign (5 of 6)" instead of "Cluster 0". Clustering never sees the
// diagnoses; this reads the record's evaluation-only reference labels AFTER clustering, counts them per
// cluster, and names each cluster by its majority. A tie is called mixed. No reference: "Cluster 0".
import type { RunRecord } from "../api/types";

const DIAGNOSIS: Record<string, string> = { B: "benign", M: "malignant" };

export interface ClusterName {
  /** Short name: "Mostly benign", "Mixed" or "Cluster 0". */
  name: string;
  /** e.g. "5 of 6 benign" or "3 benign · 3 malignant"; null without reference labels. */
  detail: string | null;
}

export function clusterNames(record: RunRecord | undefined | null): Map<number, ClusterName> {
  const out = new Map<number, ClusterName>();
  const solver = record?.outputs.solver;
  const labels = solver?.labels;
  const ids = solver?.sample_ids;
  const reference = record?.outputs.evaluation?.reference_labels as { sample_ids?: string[]; diagnosis?: string[] } | undefined;
  if (!labels || !ids) return out;
  const diagnosisById = new Map<string, string>();
  reference?.sample_ids?.forEach((id, i) => { const d = reference.diagnosis?.[i]; if (d) diagnosisById.set(id, d); });
  const counts = new Map<number, Map<string, number>>();
  labels.forEach((label, i) => {
    const byDiagnosis = counts.get(label) ?? new Map<string, number>();
    const d = diagnosisById.get(ids[i]);
    if (d) byDiagnosis.set(d, (byDiagnosis.get(d) ?? 0) + 1);
    counts.set(label, byDiagnosis);
  });
  for (const [label, byDiagnosis] of [...counts].sort((a, b) => a[0] - b[0])) {
    const total = [...byDiagnosis.values()].reduce((a, b) => a + b, 0);
    if (total === 0) { out.set(label, { name: `Cluster ${label}`, detail: null }); continue; }
    const ranked = [...byDiagnosis].sort((a, b) => b[1] - a[1]);
    const word = (d: string) => DIAGNOSIS[d] ?? d;
    if (ranked.length > 1 && ranked[0][1] === ranked[1][1]) {
      out.set(label, { name: "Mixed", detail: ranked.map(([d, n]) => `${n} ${word(d)}`).join(" · ") });
    } else {
      out.set(label, { name: `Mostly ${word(ranked[0][0])}`, detail: `${ranked[0][1]} of ${total} ${word(ranked[0][0])}` });
    }
  }
  return out;
}

/** "Mostly benign" when it exists, else "Cluster 0". */
export function clusterLabel(names: Map<number, ClusterName>, label: number | string | null): string {
  if (label === null) return "no cluster";
  return names.get(Number(label))?.name ?? `Cluster ${label}`;
}
