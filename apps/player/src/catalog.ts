import type {
  Language,
  PlayerCatalog,
  SynthesisArtifact,
} from "../shared/contracts";

export interface EvaluationSample {
  evaluationItemId: string;
  sampleId: string;
  language: Language;
  text: string;
  reference: SynthesisArtifact["reference"];
  artifacts: SynthesisArtifact[];
}

export function groupCatalog(catalog: PlayerCatalog): EvaluationSample[] {
  const samples = new Map<string, EvaluationSample>();

  for (const artifact of catalog.artifacts) {
    let sample = samples.get(artifact.evaluation_item_id);
    if (!sample) {
      sample = {
        evaluationItemId: artifact.evaluation_item_id,
        sampleId: artifact.sample_id,
        language: artifact.language,
        text: artifact.text.content,
        reference: artifact.reference,
        artifacts: [],
      };
      samples.set(artifact.evaluation_item_id, sample);
    }
    sample.artifacts.push(artifact);
  }

  return [...samples.values()];
}

export function languageLabel(language: Language): string {
  return language === "ko-KR" ? "한국어" : "English";
}
