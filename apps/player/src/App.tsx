import {
  useCallback,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import type {PlayerCatalog, SynthesisArtifact} from "../shared/contracts";
import {
  isCompleteEvaluationEntry,
  type EvaluationEntry,
} from "../shared/notes";
import {fetchCatalog} from "./api";
import {groupCatalog, languageLabel} from "./catalog";
import {ComparisonPanel} from "./components/ComparisonPanel";
import {DetailsPanel} from "./components/DetailsPanel";
import {Header} from "./components/Header";
import {
  SampleRail,
  type CandidateOption,
  type EvaluationStatusFilter,
  type LanguageFilter,
} from "./components/SampleRail";
import {useAudioPlayer} from "./useAudioPlayer";
import {useEvaluationNotes} from "./useEvaluationNotes";

type LoadState =
  | {kind: "loading"}
  | {kind: "error"}
  | {kind: "ready"; catalog: PlayerCatalog};

function matchesEvaluationStatus(
  filter: EvaluationStatusFilter,
  evaluation: EvaluationEntry | undefined,
): boolean {
  if (filter === "all") return true;
  if (filter === "unevaluated") {
    return evaluation === undefined || !isCompleteEvaluationEntry(evaluation);
  }
  if (filter === "unclassified") {
    return evaluation !== undefined && evaluation.decision === null;
  }
  return evaluation?.decision === filter;
}

export function App() {
  const [loadState, setLoadState] = useState<LoadState>({kind: "loading"});
  const [reloadToken, setReloadToken] = useState(0);
  const [query, setQuery] = useState("");
  const deferredQuery = useDeferredValue(query.trim().toLocaleLowerCase());
  const [languageFilter, setLanguageFilter] = useState<LanguageFilter>("all");
  const [evaluationStatusFilter, setEvaluationStatusFilter] =
    useState<EvaluationStatusFilter>("all");
  const [selectedModelId, setSelectedModelId] = useState("");
  const [selectedCheckpointId, setSelectedCheckpointId] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [inspectedArtifactId, setInspectedArtifactId] = useState<string | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerMode, setDrawerMode] = useState(
    () => window.matchMedia?.("(max-width: 900px)").matches ?? false,
  );
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const drawerWasOpen = useRef(false);
  const player = useAudioPlayer();
  const catalogId = loadState.kind === "ready" ? loadState.catalog.catalog_id : null;
  const evaluationNotes = useEvaluationNotes(catalogId);

  useEffect(() => {
    if (!window.matchMedia) return undefined;
    const media = window.matchMedia("(max-width: 900px)");
    const onChange = (event: MediaQueryListEvent) => {
      setDrawerMode(event.matches);
      if (!event.matches) setDrawerOpen(false);
    };
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    if (!drawerMode) {
      drawerWasOpen.current = false;
      return;
    }
    if (drawerOpen) {
      closeButtonRef.current?.focus();
    } else if (drawerWasOpen.current) {
      menuButtonRef.current?.focus();
    }
    drawerWasOpen.current = drawerOpen;
  }, [drawerMode, drawerOpen]);

  useEffect(() => {
    const controller = new AbortController();
    setLoadState({kind: "loading"});
    void fetchCatalog(controller.signal)
      .then((catalog) => setLoadState({kind: "ready", catalog}))
      .catch((error: unknown) => {
        if (error instanceof DOMException && error.name === "AbortError") return;
        setLoadState({kind: "error"});
      });
    return () => controller.abort();
  }, [reloadToken]);

  useEffect(() => {
    if (!drawerOpen) return undefined;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setDrawerOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [drawerOpen]);

  const samples = useMemo(
    () => (loadState.kind === "ready" ? groupCatalog(loadState.catalog) : []),
    [loadState],
  );
  const modelOptions = useMemo(() => {
    const options = new Map<string, CandidateOption>();
    for (const sample of samples) {
      for (const artifact of sample.artifacts) {
        if (artifact.variant !== "zero_shot") continue;
        options.set(artifact.model.model_id, {
          value: artifact.model.model_id,
          label: artifact.model.display_name,
        });
      }
    }
    return [...options.values()].sort((left, right) =>
      left.label.localeCompare(right.label, "ko"),
    );
  }, [samples]);
  const effectiveModelId = modelOptions.some((option) => option.value === selectedModelId)
    ? selectedModelId
    : (modelOptions[0]?.value ?? "");
  const checkpointOptions = useMemo(() => {
    const options = new Map<
      string,
      CandidateOption & {trainingStep: number | null; epoch: number | null}
    >();
    for (const sample of samples) {
      for (const artifact of sample.artifacts) {
        if (artifact.variant !== "fine_tuned" || artifact.model.model_id !== effectiveModelId) continue;
        const suffix = artifact.checkpoint.training_step !== null
          ? ` · step ${artifact.checkpoint.training_step}`
          : artifact.checkpoint.epoch !== null
            ? ` · epoch ${artifact.checkpoint.epoch}`
            : "";
        options.set(artifact.checkpoint.checkpoint_id, {
          value: artifact.checkpoint.checkpoint_id,
          label: `${artifact.checkpoint.display_name}${suffix}`,
          trainingStep: artifact.checkpoint.training_step,
          epoch: artifact.checkpoint.epoch,
        });
      }
    }
    return [...options.values()]
      .sort(
        (left, right) =>
          (right.trainingStep ?? -1) - (left.trainingStep ?? -1) ||
          (right.epoch ?? -1) - (left.epoch ?? -1) ||
          left.label.localeCompare(right.label, "ko"),
      )
      .map(({value, label}) => ({value, label}));
  }, [effectiveModelId, samples]);
  const effectiveCheckpointId = checkpointOptions.some(
    (option) => option.value === selectedCheckpointId,
  )
    ? selectedCheckpointId
    : (checkpointOptions[0]?.value ?? "");
  const scopeSamples = useMemo(
    () =>
      samples.filter((sample) => {
        const languageMatches = languageFilter === "all" || sample.language === languageFilter;
        const queryMatches =
          !deferredQuery ||
          sample.sampleId.toLocaleLowerCase().includes(deferredQuery) ||
          sample.text.toLocaleLowerCase().includes(deferredQuery);
        const hasZeroShot = sample.artifacts.some(
          (artifact) =>
            artifact.model.model_id === effectiveModelId &&
            artifact.variant === "zero_shot",
        );
        const hasFineTuned = sample.artifacts.some(
          (artifact) =>
            artifact.model.model_id === effectiveModelId &&
            artifact.variant === "fine_tuned" &&
            artifact.checkpoint.checkpoint_id === effectiveCheckpointId,
        );
        const candidateMatches =
          hasZeroShot && (!effectiveCheckpointId || hasFineTuned);
        return languageMatches && queryMatches && candidateMatches;
      }),
    [deferredQuery, effectiveCheckpointId, effectiveModelId, languageFilter, samples],
  );
  const completedEvaluationCount = useMemo(
    () =>
      scopeSamples.filter((sample) => {
        const evaluation =
          evaluationNotes.savedEvaluations[sample.evaluationItemId];
        return evaluation !== undefined && isCompleteEvaluationEntry(evaluation);
      }).length,
    [evaluationNotes.savedEvaluations, scopeSamples],
  );
  const filteredSamples = useMemo(() => {
    if (
      evaluationStatusFilter === "all" ||
      evaluationNotes.loadKind !== "ready"
    ) {
      return scopeSamples;
    }
    return scopeSamples.filter((sample) =>
      matchesEvaluationStatus(
        evaluationStatusFilter,
        evaluationNotes.savedEvaluations[sample.evaluationItemId],
      )
    );
  }, [
    evaluationNotes.loadKind,
    evaluationNotes.savedEvaluations,
    evaluationStatusFilter,
    scopeSamples,
  ]);
  const selectedSample =
    filteredSamples.find((sample) => sample.evaluationItemId === selectedId) ??
    filteredSamples[0] ??
    null;

  const detailArtifact = useMemo(() => {
    if (!selectedSample) return null;
    const artifacts = selectedSample.artifacts.filter(
      (artifact) => artifact.model.model_id === effectiveModelId,
    );
    return (
      artifacts.find((artifact) => artifact.artifact_id === inspectedArtifactId) ??
      artifacts.find(
        (artifact) =>
          artifact.variant === "fine_tuned" &&
          artifact.checkpoint.checkpoint_id === effectiveCheckpointId,
      ) ??
      artifacts.find((artifact) => artifact.variant === "zero_shot") ??
      null
    );
  }, [effectiveCheckpointId, effectiveModelId, inspectedArtifactId, selectedSample]);

  const comparisonCandidates = useMemo(() => {
    if (!selectedSample) return {zeroShot: null, fineTuned: null};
    return {
      zeroShot:
        selectedSample.artifacts.find(
          (artifact) =>
            artifact.model.model_id === effectiveModelId &&
            artifact.variant === "zero_shot",
        ) ?? null,
      fineTuned:
        selectedSample.artifacts.find(
          (artifact) =>
            artifact.model.model_id === effectiveModelId &&
            artifact.variant === "fine_tuned" &&
            artifact.checkpoint.checkpoint_id === effectiveCheckpointId,
        ) ?? null,
    };
  }, [effectiveCheckpointId, effectiveModelId, selectedSample]);

  useEffect(() => {
    player.stop();
  }, [effectiveCheckpointId, effectiveModelId, player.stop, selectedSample?.evaluationItemId]);

  const selectSample = useCallback((evaluationItemId: string) => {
    setSelectedId(evaluationItemId);
    setInspectedArtifactId(null);
    setDrawerOpen(false);
  }, []);

  const inspectArtifact = useCallback((artifact: SynthesisArtifact) => {
    setInspectedArtifactId(artifact.artifact_id);
  }, []);

  const selectedEvaluation = evaluationNotes.evaluationFor(
    selectedSample?.evaluationItemId ?? null,
  );

  return (
    <div className="app-shell">
      <Header
        drawerOpen={drawerOpen}
        menuButtonRef={menuButtonRef}
        onToggleDrawer={() => setDrawerOpen((open) => !open)}
      />
      <div className="app-layout">
        <SampleRail
          drawerOpen={drawerOpen}
          drawerMode={drawerMode}
          closeButtonRef={closeButtonRef}
          loadKind={loadState.kind}
          samples={filteredSamples}
          selectedId={selectedSample?.evaluationItemId ?? null}
          query={query}
          languageFilter={languageFilter}
          evaluationStatusFilter={evaluationStatusFilter}
          evaluationLoadKind={evaluationNotes.loadKind}
          completedEvaluationCount={completedEvaluationCount}
          scopeSampleCount={scopeSamples.length}
          visibleSampleCount={filteredSamples.length}
          modelOptions={modelOptions}
          checkpointOptions={checkpointOptions}
          modelId={effectiveModelId}
          checkpointId={effectiveCheckpointId}
          onClose={() => setDrawerOpen(false)}
          onQueryChange={setQuery}
          onLanguageChange={setLanguageFilter}
          onEvaluationStatusChange={(filter) => {
            setEvaluationStatusFilter(filter);
            setSelectedId(null);
            setInspectedArtifactId(null);
          }}
          onModelChange={(modelId) => {
            setSelectedModelId(modelId);
            setSelectedCheckpointId("");
            setSelectedId(null);
            setInspectedArtifactId(null);
          }}
          onCheckpointChange={(checkpointId) => {
            setSelectedCheckpointId(checkpointId);
            setSelectedId(null);
            setInspectedArtifactId(null);
          }}
          onSelect={selectSample}
        />
        {drawerOpen ? <button className="drawer-scrim" type="button" aria-label="샘플 목록 닫기" onClick={() => setDrawerOpen(false)} /> : null}
        <main className="workspace">
          {loadState.kind === "loading" ? (
            <div className="state-message" role="status">샘플을 불러오는 중입니다.</div>
          ) : null}
          {loadState.kind === "error" ? (
            <div className="state-message" role="alert">
              <p>샘플 목록을 불러오지 못했습니다.</p>
              <button type="button" onClick={() => setReloadToken((token) => token + 1)}>다시 시도</button>
            </div>
          ) : null}
          {loadState.kind === "ready" && !selectedSample ? (
            <div className="state-message" role="status">일치하는 샘플이 없습니다.</div>
          ) : null}
          {selectedSample && detailArtifact ? (
            <>
              <section className="sample-heading">
                <p>{languageLabel(selectedSample.language)} · <span>{selectedSample.sampleId}</span></p>
                <h1>{selectedSample.text}</h1>
              </section>
              <ComparisonPanel
                sample={selectedSample}
                zeroShot={comparisonCandidates.zeroShot}
                fineTuned={comparisonCandidates.fineTuned}
                playerState={player.state}
                onToggle={player.toggle}
                onSeek={player.seek}
                onInspectArtifact={inspectArtifact}
              />
              <DetailsPanel
                artifact={detailArtifact}
                evaluation={selectedEvaluation.draft}
                evaluationDirty={selectedEvaluation.dirty}
                notesLoadKind={evaluationNotes.loadKind}
                noteSaveState={evaluationNotes.saveState}
                notesCatalogChanged={evaluationNotes.catalogChanged}
                evaluationItemId={selectedSample.evaluationItemId}
                onEvaluationChange={(evaluation) =>
                  evaluationNotes.changeEvaluation(
                    selectedSample.evaluationItemId,
                    evaluation,
                  )
                }
                onPageReload={() => window.location.reload()}
                onNoteReload={evaluationNotes.reload}
                onNoteSave={() =>
                  evaluationNotes.saveNote(selectedSample.evaluationItemId)
                }
              />
            </>
          ) : null}
        </main>
      </div>
      <footer className="status-strip">
        <span>{selectedSample ? Number(Boolean(comparisonCandidates.zeroShot)) + Number(Boolean(comparisonCandidates.fineTuned)) + 1 : 0}개 결과 · {import.meta.env.DEV ? "샘플 fixture" : "비공개 catalog"}</span>
        <span>{loadState.kind === "loading" ? "동기화 중" : loadState.kind === "error" ? "동기화 실패" : "마지막 동기화 방금 전"}</span>
      </footer>
    </div>
  );
}
