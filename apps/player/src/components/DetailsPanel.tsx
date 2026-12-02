import {useRef, useState, type KeyboardEvent} from "react";

import type {SynthesisArtifact} from "../../shared/contracts";
import {
  COMMON_EVALUATION_ISSUE_TAGS,
  ENGLISH_EVALUATION_ISSUE_TAGS,
  EVALUATION_ISSUE_TAGS,
  KOREAN_EVALUATION_ISSUE_TAGS,
  MAX_NOTE_CODE_POINTS,
  type EvaluationEntry,
  type EvaluationIssueTag,
  type EvaluationRating,
} from "../../shared/notes";
import {languageLabel} from "../catalog";
import type {NoteSaveState} from "../useEvaluationNotes";

interface DetailsPanelProps {
  artifact: SynthesisArtifact;
  evaluationItemId: string;
  evaluation: EvaluationEntry;
  evaluationDirty: boolean;
  notesLoadKind: "idle" | "loading" | "error" | "ready";
  noteSaveState: NoteSaveState;
  notesCatalogChanged: boolean;
  onEvaluationChange: (value: EvaluationEntry) => void;
  onPageReload: () => void;
  onNoteReload: () => void;
  onNoteSave: () => void | Promise<void>;
}

type RatingKey = keyof EvaluationEntry["ratings"];
type Decision = NonNullable<EvaluationEntry["decision"]>;

const DECISIONS: Array<{value: Decision; label: string}> = [
  {value: "good", label: "좋음"},
  {value: "hold", label: "보류"},
  {value: "drop", label: "제외"},
];

const RATING_SCALES: Array<{
  key: RatingKey;
  label: string;
  anchors: [string, string, string];
}> = [
  {
    key: "overall",
    label: "종합 품질",
    anchors: ["1 못 씀", "3 수정하면 사용", "5 바로 사용"],
  },
  {
    key: "speaker_similarity",
    label: "내 목소리 유사도",
    anchors: ["1 다른 사람", "3 어느 정도 닮음", "5 내 목소리"],
  },
  {
    key: "pronunciation_fluency",
    label: "발음·유창성",
    anchors: ["1 자주 부자연", "3 일부 어색", "5 자연·정확"],
  },
  {
    key: "tone_stability",
    label: "톤 안정성",
    anchors: ["1 크게 흔들림", "3 조금 흔들림", "5 안정적"],
  },
];

const RATINGS: EvaluationRating[] = [1, 2, 3, 4, 5];

const ISSUE_LABELS: Record<EvaluationIssueTag, string> = {
  pitch_high: "피치 높음",
  pitch_low: "피치 낮음",
  ending_slurred: "말끝 흐림",
  intonation_stiff: "억양 딱딱함",
  pace_fast: "속도 빠름",
  pace_slow: "속도 느림",
  tone_unstable: "톤 변화 심함",
  audio_cutoff: "앞뒤 잘림",
  english_konglish: "콩글리시 발음",
  english_stress: "영어 강세 부자연",
  english_pronunciation: "단어 발음 오류",
  korean_articulation: "발음 뭉개짐",
  korean_final_consonant: "받침 불명확",
};

function metric(value: number | null, percent = true): string {
  if (value === null) return "측정 전";
  return percent ? `${(value * 100).toFixed(1)}%` : value.toFixed(3);
}

export function DetailsPanel({
  artifact,
  evaluationItemId,
  evaluation,
  evaluationDirty,
  notesLoadKind,
  noteSaveState,
  notesCatalogChanged,
  onEvaluationChange,
  onPageReload,
  onNoteReload,
  onNoteSave,
}: DetailsPanelProps) {
  const [tab, setTab] = useState<"details" | "evaluation">("details");
  const detailsTabRef = useRef<HTMLButtonElement>(null);
  const evaluationTabRef = useRef<HTMLButtonElement>(null);
  const errorMetricLabel = artifact.language === "ko-KR" ? "CER" : "WER";
  const errorMetric = artifact.language === "ko-KR" ? artifact.metrics.cer : artifact.metrics.wer;
  const activeSaveState =
    noteSaveState.kind !== "idle" &&
    noteSaveState.evaluationItemId === evaluationItemId
      ? noteSaveState
      : {kind: "idle" as const};
  const isSaving = activeSaveState.kind === "saving";
  const anySaveInFlight = noteSaveState.kind === "saving";
  const canEdit = notesLoadKind === "ready" && !notesCatalogChanged;
  const noteLength = [...evaluation.note].length;
  const languageIssueTags = artifact.language === "en-US"
    ? ENGLISH_EVALUATION_ISSUE_TAGS
    : KOREAN_EVALUATION_ISSUE_TAGS;
  const visibleIssueTags = [...COMMON_EVALUATION_ISSUE_TAGS, ...languageIssueTags];

  let statusText = "서버에 저장된 평가입니다.";
  let statusRole: "status" | "alert" = "status";
  if (notesLoadKind === "idle" || notesLoadKind === "loading") {
    statusText = "평가를 불러오는 중입니다.";
  } else if (notesCatalogChanged) {
    statusText = "페이지를 새로고침하기 전에는 평가를 저장할 수 없습니다.";
  } else if (notesLoadKind === "error") {
    statusText = "평가를 불러오지 못했습니다.";
    statusRole = "alert";
  } else if (activeSaveState.kind === "saving") {
    statusText = "평가를 저장하는 중입니다.";
  } else if (anySaveInFlight) {
    statusText = "다른 샘플의 평가를 저장하는 중입니다.";
  } else if (activeSaveState.kind === "error") {
    statusText = activeSaveState.conflict
      ? "다른 기기의 변경을 반영했습니다. 평가를 확인한 뒤 다시 저장해 주세요."
      : "평가를 저장하지 못했습니다. 다시 저장해 주세요.";
    statusRole = "alert";
  } else if (evaluationDirty) {
    statusText = "저장되지 않은 변경사항이 있습니다.";
  } else if (activeSaveState.kind === "saved") {
    statusText = "평가가 저장되었습니다.";
  }

  const changeDecision = (decision: Decision) => {
    onEvaluationChange({
      ...evaluation,
      decision: evaluation.decision === decision ? null : decision,
    });
  };

  const changeRating = (key: RatingKey, rating: EvaluationRating) => {
    onEvaluationChange({
      ...evaluation,
      ratings: {
        ...evaluation.ratings,
        [key]: evaluation.ratings[key] === rating ? null : rating,
      },
    });
  };

  const changeIssueTag = (tag: EvaluationIssueTag) => {
    const selected = new Set(evaluation.issue_tags);
    if (selected.has(tag)) selected.delete(tag);
    else selected.add(tag);
    onEvaluationChange({
      ...evaluation,
      issue_tags: EVALUATION_ISSUE_TAGS.filter((candidate) => selected.has(candidate)),
    });
  };

  const moveTabFocus = (event: KeyboardEvent<HTMLButtonElement>) => {
    let nextTab: "details" | "evaluation" | null = null;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      nextTab = tab === "details" ? "evaluation" : "details";
    } else if (event.key === "Home") {
      nextTab = "details";
    } else if (event.key === "End") {
      nextTab = "evaluation";
    }
    if (!nextTab) return;
    event.preventDefault();
    setTab(nextTab);
    (nextTab === "details" ? detailsTabRef : evaluationTabRef).current?.focus();
  };

  return (
    <section className="details-panel">
      <div className="detail-tabs" role="tablist" aria-label="샘플 세부 정보">
        <button
          ref={detailsTabRef}
          id="details-tab"
          type="button"
          role="tab"
          aria-selected={tab === "details"}
          aria-controls="details-panel"
          tabIndex={tab === "details" ? 0 : -1}
          onClick={() => setTab("details")}
          onKeyDown={moveTabFocus}
        >
          세부 정보
        </button>
        <button
          ref={evaluationTabRef}
          id="evaluation-tab"
          type="button"
          role="tab"
          aria-selected={tab === "evaluation"}
          aria-controls="evaluation-panel"
          tabIndex={tab === "evaluation" ? 0 : -1}
          onClick={() => setTab("evaluation")}
          onKeyDown={moveTabFocus}
        >
          평가
        </button>
      </div>
        <dl
          id="details-panel"
          role="tabpanel"
          aria-labelledby="details-tab"
          className="definition-list"
          hidden={tab !== "details"}
        >
          <div><dt>모델</dt><dd>{artifact.model.display_name}</dd></div>
          <div><dt>체크포인트</dt><dd>{artifact.checkpoint.display_name}</dd></div>
          <div><dt>언어</dt><dd>{languageLabel(artifact.language)}</dd></div>
          <div><dt>{errorMetricLabel}</dt><dd>{metric(errorMetric)}</dd></div>
          <div><dt>화자 유사도</dt><dd>{metric(artifact.metrics.speaker_similarity, false)}</dd></div>
          <div>
            <dt>생성 설정</dt>
            <dd>seed {artifact.settings.seed} · temperature {artifact.settings.temperature ?? "—"}</dd>
          </div>
        </dl>
        <div
          id="evaluation-panel"
          role="tabpanel"
          aria-labelledby="evaluation-tab"
          className="notes-panel evaluation-panel"
          hidden={tab !== "evaluation"}
        >
          {notesLoadKind === "error" && !notesCatalogChanged ? (
            <div className="note-load-error" role="alert">
              <span>서버 평가를 불러올 수 없습니다.</span>
              <button type="button" onClick={onNoteReload}>다시 불러오기</button>
            </div>
          ) : null}
          {notesCatalogChanged ? (
            <div className="note-load-error" role="alert">
              <span>샘플 목록이 바뀌었습니다.</span>
              <button type="button" onClick={onPageReload}>페이지 새로고침</button>
            </div>
          ) : null}

          <section className="evaluation-block" aria-labelledby="decision-heading">
            <div className="evaluation-block-heading">
              <h3 id="decision-heading">1차 판정</h3>
              <p>먼저 빠르게 분류해도 됩니다.</p>
            </div>
            <div className="decision-control" role="group" aria-label="1차 판정">
              {DECISIONS.map((decision) => (
                <button
                  key={decision.value}
                  type="button"
                  disabled={!canEdit}
                  aria-pressed={evaluation.decision === decision.value}
                  onClick={() => changeDecision(decision.value)}
                >
                  {decision.label}
                </button>
              ))}
            </div>
          </section>

          <section className="evaluation-block" aria-labelledby="ratings-heading">
            <div className="evaluation-block-heading">
              <h3 id="ratings-heading">세부 점수</h3>
              <p>평가를 완료하려면 네 항목을 모두 채워 주세요.</p>
            </div>
            <div className="rating-list">
              {RATING_SCALES.map((scale) => (
                <fieldset key={scale.key} className="rating-field">
                  <legend>{scale.label}</legend>
                  <div
                    className="rating-control"
                    role="group"
                    aria-label={`${scale.label} 점수`}
                    aria-describedby={`${scale.key}-rating-anchors`}
                  >
                    {RATINGS.map((rating) => (
                      <button
                        key={rating}
                        type="button"
                        disabled={!canEdit}
                        aria-label={`${scale.label} ${rating}점`}
                        aria-pressed={evaluation.ratings[scale.key] === rating}
                        onClick={() => changeRating(scale.key, rating)}
                      >
                        {rating}
                      </button>
                    ))}
                  </div>
                  <div id={`${scale.key}-rating-anchors`} className="rating-anchors">
                    {scale.anchors.map((anchor) => <span key={anchor}>{anchor}</span>)}
                  </div>
                </fieldset>
              ))}
            </div>
          </section>

          <section className="evaluation-block" aria-labelledby="issues-heading">
            <div className="evaluation-block-heading">
              <h3 id="issues-heading">문제 태그</h3>
              <p>여러 개를 선택할 수 있습니다.</p>
            </div>
            <div className="issue-tags">
              {visibleIssueTags.map((tag) => (
                <label
                  key={tag}
                  className={tag === "english_konglish" ? "issue-tag issue-tag--prominent" : "issue-tag"}
                >
                  <input
                    type="checkbox"
                    checked={evaluation.issue_tags.includes(tag)}
                    disabled={!canEdit}
                    onChange={() => changeIssueTag(tag)}
                  />
                  <span>{ISSUE_LABELS[tag]}</span>
                </label>
              ))}
            </div>
          </section>

          <section className="evaluation-block evaluation-note" aria-labelledby="memo-heading">
            <div className="evaluation-block-heading">
              <h3 id="memo-heading">메모 <span>(선택)</span></h3>
              <p>점수와 태그로 설명하기 어려운 부분만 적어 주세요.</p>
            </div>
            <textarea
              aria-label="평가 메모"
              value={evaluation.note}
              disabled={!canEdit}
              aria-describedby="note-save-status note-character-count"
              onChange={(event) => {
                const note = event.currentTarget.value;
                if ([...note].length <= MAX_NOTE_CODE_POINTS) {
                  onEvaluationChange({...evaluation, note});
                }
              }}
            />
          </section>

          <div className="note-actions">
            <p
              id="note-save-status"
              className={`note-save-status${statusRole === "alert" ? " note-save-status--error" : ""}`}
              role={statusRole}
              aria-live={statusRole === "alert" ? "assertive" : "polite"}
            >
              {statusText}
            </p>
            <span id="note-character-count" className="note-character-count">
              {noteLength.toLocaleString("ko-KR")} / {MAX_NOTE_CODE_POINTS.toLocaleString("ko-KR")}
            </span>
            <button
              className="note-save-button"
              type="button"
              disabled={!canEdit || !evaluationDirty || anySaveInFlight}
              onClick={() => void onNoteSave()}
            >
              {notesCatalogChanged
                ? "저장 불가"
                : isSaving
                ? "저장 중"
                : activeSaveState.kind === "error"
                  ? "다시 저장"
                  : "저장"}
            </button>
          </div>
        </div>
    </section>
  );
}
