import type {KeyboardEvent, Ref} from "react";

import type {Language} from "../../shared/contracts";
import type {EvaluationSample} from "../catalog";
import {CloseIcon, SearchIcon} from "./Icons";

export type LanguageFilter = "all" | Language;
export type EvaluationStatusFilter =
  | "all"
  | "unevaluated"
  | "good"
  | "hold"
  | "drop"
  | "unclassified";
export type CatalogLoadKind = "loading" | "error" | "ready";
export type EvaluationLoadKind = "idle" | "loading" | "error" | "ready";

export interface CandidateOption {
  value: string;
  label: string;
}

interface SampleRailProps {
  drawerOpen: boolean;
  drawerMode: boolean;
  closeButtonRef: Ref<HTMLButtonElement>;
  loadKind: CatalogLoadKind;
  samples: EvaluationSample[];
  selectedId: string | null;
  query: string;
  languageFilter: LanguageFilter;
  evaluationStatusFilter: EvaluationStatusFilter;
  evaluationLoadKind: EvaluationLoadKind;
  completedEvaluationCount: number;
  scopeSampleCount: number;
  visibleSampleCount: number;
  modelOptions: CandidateOption[];
  checkpointOptions: CandidateOption[];
  modelId: string;
  checkpointId: string;
  onClose: () => void;
  onQueryChange: (value: string) => void;
  onLanguageChange: (value: LanguageFilter) => void;
  onEvaluationStatusChange: (value: EvaluationStatusFilter) => void;
  onModelChange: (value: string) => void;
  onCheckpointChange: (value: string) => void;
  onSelect: (evaluationItemId: string) => void;
}

const FILTERS: Array<{value: LanguageFilter; label: string}> = [
  {value: "all", label: "전체"},
  {value: "ko-KR", label: "한국어"},
  {value: "en-US", label: "English"},
];

const EVALUATION_STATUS_FILTERS: Array<{
  value: EvaluationStatusFilter;
  label: string;
}> = [
  {value: "all", label: "전체"},
  {value: "unevaluated", label: "미완료"},
  {value: "good", label: "좋음"},
  {value: "hold", label: "보류"},
  {value: "drop", label: "제외"},
  {value: "unclassified", label: "메모만/미분류"},
];

export function SampleRail({
  drawerOpen,
  drawerMode,
  closeButtonRef,
  loadKind,
  samples,
  selectedId,
  query,
  languageFilter,
  evaluationStatusFilter,
  evaluationLoadKind,
  completedEvaluationCount,
  scopeSampleCount,
  visibleSampleCount,
  modelOptions,
  checkpointOptions,
  modelId,
  checkpointId,
  onClose,
  onQueryChange,
  onLanguageChange,
  onEvaluationStatusChange,
  onModelChange,
  onCheckpointChange,
  onSelect,
}: SampleRailProps) {
  const evaluationReady =
    loadKind === "ready" && evaluationLoadKind === "ready";
  const evaluationUnavailable =
    loadKind === "error" || evaluationLoadKind === "error";
  const evaluationProgressAnnouncement = evaluationReady
    ? `평가 진행: 현재 범위 ${scopeSampleCount}개 중 ${completedEvaluationCount}개 완료, ${visibleSampleCount}개 표시`
    : evaluationUnavailable
      ? "평가 진행 집계 불가"
      : "평가 진행 불러오는 중";
  const handleDrawerKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    if (!drawerMode || !drawerOpen || event.key !== "Tab") return;
    const focusable = [...event.currentTarget.querySelectorAll<HTMLElement>(
      'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [href], [tabindex]:not([tabindex="-1"])',
    )].filter((element) => !element.hasAttribute("inert"));
    const first = focusable[0];
    const last = focusable.at(-1);
    if (!first || !last) return;
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };

  return (
    <aside
      id="sample-rail"
      className={`sample-rail${drawerOpen ? " sample-rail--open" : ""}`}
      aria-label="평가 샘플"
      aria-hidden={drawerMode && !drawerOpen ? true : undefined}
      aria-modal={drawerMode && drawerOpen ? true : undefined}
      role={drawerMode ? "dialog" : undefined}
      inert={drawerMode && !drawerOpen}
      onKeyDown={handleDrawerKeyDown}
    >
      <div className="rail-head">
        <h2>샘플</h2>
        <button ref={closeButtonRef} className="icon-button rail-close" type="button" aria-label="샘플 목록 닫기" onClick={onClose}>
          <CloseIcon />
        </button>
      </div>
      <label className="search-field">
        <SearchIcon />
        <span className="sr-only">문장 또는 ID 검색</span>
        <input
          type="search"
          value={query}
          disabled={loadKind !== "ready"}
          placeholder="문장 또는 ID 검색"
          onChange={(event) => onQueryChange(event.currentTarget.value)}
        />
      </label>
      <div className="language-filters" role="group" aria-label="언어 필터">
        {FILTERS.map((filter) => (
          <button
            key={filter.value}
            type="button"
            disabled={loadKind !== "ready"}
            aria-pressed={languageFilter === filter.value}
            onClick={() => onLanguageChange(filter.value)}
          >
            {filter.label}
          </button>
        ))}
      </div>
      <div className="candidate-filters" role="group" aria-label="모델 및 평가 필터">
        <label>
          <span>모델</span>
          <select
            aria-label="모델 선택"
            value={modelId}
            disabled={loadKind !== "ready" || modelOptions.length === 0}
            onChange={(event) => onModelChange(event.currentTarget.value)}
          >
            {modelOptions.length === 0 ? (
              <option value="">{loadKind === "loading" ? "불러오는 중" : "모델 없음"}</option>
            ) : null}
            {modelOptions.map((option) => (
              <option key={option.value} value={option.value}>{option.label}</option>
            ))}
          </select>
        </label>
        <label>
          <span>체크포인트</span>
          <select
            aria-label="체크포인트 선택"
            value={checkpointId}
            disabled={loadKind !== "ready" || checkpointOptions.length === 0}
            onChange={(event) => onCheckpointChange(event.currentTarget.value)}
          >
            {checkpointOptions.length === 0 ? (
              <option value="">{loadKind === "loading" ? "불러오는 중" : "학습 결과 없음"}</option>
            ) : null}
            {checkpointOptions.map((option) => (
              <option key={option.value} value={option.value}>{option.label}</option>
            ))}
          </select>
        </label>
        <label>
          <span>평가 상태</span>
          <select
            aria-label="평가 상태 선택"
            value={evaluationReady ? evaluationStatusFilter : "all"}
            disabled={!evaluationReady}
            onChange={(event) =>
              onEvaluationStatusChange(
                event.currentTarget.value as EvaluationStatusFilter,
              )
            }
          >
            {EVALUATION_STATUS_FILTERS.map((filter) => (
              <option key={filter.value} value={filter.value}>{filter.label}</option>
            ))}
          </select>
        </label>
        <div
          className="evaluation-progress"
          role="status"
          aria-label={evaluationProgressAnnouncement}
          aria-live="polite"
          aria-atomic="true"
        >
          <span className="evaluation-progress-label">현재 범위</span>
          <strong>
            {evaluationReady
              ? `${completedEvaluationCount} / ${scopeSampleCount} 완료`
              : evaluationUnavailable
                ? "집계 불가"
                : "불러오는 중"}
          </strong>
          {evaluationReady ? (
            <span className="evaluation-progress-visible">
              {visibleSampleCount}개 표시
            </span>
          ) : null}
        </div>
      </div>
      <nav className="sample-list" aria-label="샘플 목록">
        {loadKind === "loading" ? (
          <p className="rail-empty" role="status">샘플을 불러오는 중입니다.</p>
        ) : loadKind === "error" ? (
          <p className="rail-empty" role="alert">샘플을 불러오지 못했습니다.</p>
        ) : samples.length > 0 ? (
          samples.map((sample) => {
            const selected = sample.evaluationItemId === selectedId;
            return (
              <button
                key={sample.evaluationItemId}
                className={`sample-row${selected ? " sample-row--selected" : ""}`}
                type="button"
                aria-current={selected ? "true" : undefined}
                onClick={() => onSelect(sample.evaluationItemId)}
              >
                <span className="sample-id">{sample.sampleId}</span>
                <span className="sample-preview">{sample.text}</span>
              </button>
            );
          })
        ) : (
          <p className="rail-empty">일치하는 샘플이 없습니다.</p>
        )}
      </nav>
    </aside>
  );
}
