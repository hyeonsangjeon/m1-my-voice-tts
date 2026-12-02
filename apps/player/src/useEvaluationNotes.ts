import {useEffect, useMemo, useRef, useState} from "react";

import {
  emptyEvaluationEntry,
  isEmptyEvaluationEntry,
  type EvaluationEntry,
} from "../shared/notes";
import {
  fetchEvaluationNotes,
  NotesError,
  saveEvaluationNote,
} from "./api";

interface EvaluationStateEntry {
  draft: EvaluationEntry;
  saved: EvaluationEntry;
}

type NotesState =
  | {kind: "idle"}
  | {kind: "loading"; catalogId: string}
  | {kind: "error"; catalogId: string}
  | {
      kind: "ready";
      catalogId: string;
      revision: string | null;
      entries: Record<string, EvaluationStateEntry>;
    };

export type NoteSaveState =
  | {kind: "idle"}
  | {kind: "saving"; evaluationItemId: string}
  | {kind: "saved"; evaluationItemId: string}
  | {
      kind: "error";
      evaluationItemId: string;
      conflict: boolean;
      catalogChanged: boolean;
    };

function cloneEvaluation(evaluation: EvaluationEntry): EvaluationEntry {
  return {
    ...evaluation,
    ratings: {...evaluation.ratings},
    issue_tags: [...evaluation.issue_tags],
  };
}

function emptyEvaluation(): EvaluationEntry {
  return emptyEvaluationEntry();
}

function evaluationsEqual(left: EvaluationEntry, right: EvaluationEntry): boolean {
  return (
    left.decision === right.decision &&
    left.ratings.overall === right.ratings.overall &&
    left.ratings.speaker_similarity === right.ratings.speaker_similarity &&
    left.ratings.pronunciation_fluency === right.ratings.pronunciation_fluency &&
    left.ratings.tone_stability === right.ratings.tone_stability &&
    left.note === right.note &&
    left.issue_tags.length === right.issue_tags.length &&
    left.issue_tags.every((tag, index) => tag === right.issue_tags[index])
  );
}

function entriesFromEvaluations(
  evaluations: Record<string, EvaluationEntry>,
): Record<string, EvaluationStateEntry> {
  return Object.fromEntries(
    Object.entries(evaluations).map(([evaluationItemId, evaluation]) => [
      evaluationItemId,
      {draft: cloneEvaluation(evaluation), saved: cloneEvaluation(evaluation)},
    ]),
  );
}

function mergeServerEvaluations(
  entries: Record<string, EvaluationStateEntry>,
  serverEvaluations: Record<string, EvaluationEntry>,
  submitted?: {evaluationItemId: string; evaluation: EvaluationEntry},
): Record<string, EvaluationStateEntry> {
  const merged: Record<string, EvaluationStateEntry> = {};
  const evaluationItemIds = new Set([
    ...Object.keys(entries),
    ...Object.keys(serverEvaluations),
  ]);
  for (const evaluationItemId of evaluationItemIds) {
    const current = entries[evaluationItemId] ?? {
      draft: emptyEvaluation(),
      saved: emptyEvaluation(),
    };
    const saved = cloneEvaluation(
      serverEvaluations[evaluationItemId] ?? emptyEvaluation(),
    );
    const draft = submitted?.evaluationItemId === evaluationItemId
      ? evaluationsEqual(current.draft, submitted.evaluation)
        ? cloneEvaluation(saved)
        : current.draft
      : evaluationsEqual(current.draft, current.saved)
        ? cloneEvaluation(saved)
        : current.draft;
    if (
      !evaluationsEqual(draft, emptyEvaluation()) ||
      !evaluationsEqual(saved, emptyEvaluation())
    ) {
      merged[evaluationItemId] = {draft, saved};
    }
  }
  return merged;
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

export function useEvaluationNotes(catalogId: string | null) {
  const [state, setState] = useState<NotesState>({kind: "idle"});
  const [saveState, setSaveState] = useState<NoteSaveState>({kind: "idle"});
  const [catalogChanged, setCatalogChanged] = useState(false);
  const [reloadToken, setReloadToken] = useState(0);
  const saveInFlightRef = useRef(false);
  const savedEvaluations = useMemo<Record<string, EvaluationEntry>>(() => {
    if (state.kind !== "ready") return {};
    const evaluations: Record<string, EvaluationEntry> = {};
    for (const [evaluationItemId, entry] of Object.entries(state.entries)) {
      if (!isEmptyEvaluationEntry(entry.saved)) {
        evaluations[evaluationItemId] = entry.saved;
      }
    }
    return evaluations;
  }, [state]);

  useEffect(() => {
    if (!catalogId) {
      setState({kind: "idle"});
      setSaveState({kind: "idle"});
      setCatalogChanged(false);
      return undefined;
    }

    const controller = new AbortController();
    setState({kind: "loading", catalogId});
    setSaveState({kind: "idle"});
    setCatalogChanged(false);
    void fetchEvaluationNotes(catalogId, controller.signal)
      .then((response) => {
        setState({
          kind: "ready",
          catalogId,
          revision: response.revision,
          entries: entriesFromEvaluations(response.evaluations),
        });
      })
      .catch((error: unknown) => {
        if (isAbortError(error)) return;
        const staleCatalog =
          error instanceof NotesError &&
          error.status === 409 &&
          error.code === "catalog_changed";
        if (staleCatalog) setCatalogChanged(true);
        setState({kind: "error", catalogId});
      });
    return () => controller.abort();
  }, [catalogId, reloadToken]);

  function evaluationFor(
    evaluationItemId: string | null,
  ): EvaluationStateEntry & {dirty: boolean} {
    const entry =
      evaluationItemId && state.kind === "ready"
        ? state.entries[evaluationItemId] ?? {
            draft: emptyEvaluation(),
            saved: emptyEvaluation(),
          }
        : {draft: emptyEvaluation(), saved: emptyEvaluation()};
    return {...entry, dirty: !evaluationsEqual(entry.draft, entry.saved)};
  }

  function changeEvaluation(
    evaluationItemId: string,
    draft: EvaluationEntry,
  ): void {
    if (catalogChanged) return;
    setState((current) => {
      if (current.kind !== "ready") return current;
      const existing = current.entries[evaluationItemId] ?? {
        draft: emptyEvaluation(),
        saved: emptyEvaluation(),
      };
      return {
        ...current,
        entries: {
          ...current.entries,
          [evaluationItemId]: {...existing, draft: cloneEvaluation(draft)},
        },
      };
    });
    setSaveState((current) =>
      current.kind !== "idle" &&
      current.kind !== "saving" &&
      current.evaluationItemId === evaluationItemId
        ? {kind: "idle"}
        : current,
    );
  }

  async function saveNote(evaluationItemId: string): Promise<void> {
    if (state.kind !== "ready" || catalogChanged || saveInFlightRef.current) return;
    const entry = state.entries[evaluationItemId] ?? {
      draft: emptyEvaluation(),
      saved: emptyEvaluation(),
    };
    if (evaluationsEqual(entry.draft, entry.saved)) return;
    const submitted = {
      evaluationItemId,
      evaluation: cloneEvaluation(entry.draft),
    };
    const requestCatalogId = state.catalogId;
    saveInFlightRef.current = true;
    setSaveState({kind: "saving", evaluationItemId});
    try {
      const response = await saveEvaluationNote({
        catalogId: requestCatalogId,
        evaluationItemId,
        evaluation: submitted.evaluation,
        revision: state.revision,
      });
      setState((current) =>
        current.kind === "ready" && current.catalogId === requestCatalogId
          ? {
              ...current,
              revision: response.revision,
              entries: mergeServerEvaluations(
                current.entries,
                response.evaluations,
                submitted,
              ),
            }
          : current,
      );
      setSaveState({kind: "saved", evaluationItemId});
    } catch (error: unknown) {
      if (isAbortError(error)) return;
      const notesConflict =
        error instanceof NotesError &&
        error.status === 409 &&
        error.code === "notes_changed";
      const staleCatalog =
        error instanceof NotesError &&
        error.status === 409 &&
        error.code === "catalog_changed";
      if (staleCatalog) setCatalogChanged(true);

      if (notesConflict) {
        try {
          const response = await fetchEvaluationNotes(requestCatalogId);
          setState((current) =>
            current.kind === "ready" && current.catalogId === requestCatalogId
              ? {
                  ...current,
                  revision: response.revision,
                  entries: mergeServerEvaluations(
                    current.entries,
                    response.evaluations,
                  ),
                }
              : current,
          );
          setSaveState({
            kind: "error",
            evaluationItemId,
            conflict: true,
            catalogChanged: false,
          });
          return;
        } catch (refreshError: unknown) {
          const catalogChangedDuringRefresh =
            refreshError instanceof NotesError &&
            refreshError.status === 409 &&
            refreshError.code === "catalog_changed";
          if (catalogChangedDuringRefresh) setCatalogChanged(true);
          setSaveState({
            kind: "error",
            evaluationItemId,
            conflict: false,
            catalogChanged: catalogChangedDuringRefresh,
          });
          return;
        }
      }
      setSaveState({
        kind: "error",
        evaluationItemId,
        conflict: false,
        catalogChanged: staleCatalog,
      });
    } finally {
      saveInFlightRef.current = false;
    }
  }

  return {
    loadKind: state.kind,
    saveState,
    catalogChanged,
    savedEvaluations,
    evaluationFor,
    changeEvaluation,
    saveNote,
    reload: () => setReloadToken((token) => token + 1),
  };
}
