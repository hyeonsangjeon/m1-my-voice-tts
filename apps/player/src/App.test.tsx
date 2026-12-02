import {render, screen, waitFor, within} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {beforeEach, describe, expect, it, vi} from "vitest";

import {
  emptyEvaluationEntry,
  type EvaluationEntry,
} from "../shared/notes";
import {App} from "./App";
import * as api from "./api";
import stylesCss from "./styles.css?raw";

vi.mock("./api", async () => {
  const actual = await vi.importActual<typeof import("./api")>("./api");
  return {
    ...actual,
    fetchEvaluationNotes: vi.fn(),
    saveEvaluationNote: vi.fn(),
  };
});

const CATALOG_ID = "cat_00000000000000000000000000000001";
const FIRST_EVALUATION_ID = "eval_00000000000000000000000000000001";
const SECOND_EVALUATION_ID = "eval_00000000000000000000000000000002";
const THIRD_EVALUATION_ID = "eval_00000000000000000000000000000003";

const STRUCTURED_KOREAN_EVALUATION: EvaluationEntry = {
  decision: "good",
  ratings: {
    overall: 4,
    speaker_similarity: 5,
    pronunciation_fluency: 3,
    tone_stability: 4,
  },
  issue_tags: ["korean_articulation"],
  note: "자연스러운 억양",
};

function notesResponse(
  evaluations: Record<string, string | EvaluationEntry> = {},
  revision: string | null = null,
) {
  const normalized = Object.fromEntries(
    Object.entries(evaluations).map(([evaluationItemId, evaluation]) => [
      evaluationItemId,
      typeof evaluation === "string"
        ? {...emptyEvaluationEntry(), note: evaluation}
        : evaluation,
    ]),
  );
  return {
    schema_version: "t07-evaluation-notes-response.v2" as const,
    catalog_id: CATALOG_ID,
    revision,
    evaluations: normalized,
  };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return {promise, resolve, reject};
}

class FakeAudio {
  currentTime = 0;
  duration = 4;
  paused = true;
  preload = "";
  private listeners = new Map<string, Set<() => void>>();

  constructor(readonly src: string) {}

  addEventListener(name: string, listener: () => void) {
    const listeners = this.listeners.get(name) ?? new Set();
    listeners.add(listener);
    this.listeners.set(name, listeners);
  }

  private emit(name: string) {
    for (const listener of this.listeners.get(name) ?? []) listener();
  }

  async play() {
    this.paused = false;
    this.emit("play");
  }

  pause() {
    this.paused = true;
    this.emit("pause");
  }

  load() {}
  removeAttribute() {}
}

describe("Voice Lab", () => {
  beforeEach(() => {
    vi.stubGlobal("Audio", FakeAudio);
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: vi.fn(() => "blob:public-demo-tone"),
    });
    vi.mocked(api.fetchEvaluationNotes).mockReset();
    vi.mocked(api.fetchEvaluationNotes).mockResolvedValue(notesResponse());
    vi.mocked(api.saveEvaluationNote).mockReset();
    vi.mocked(api.saveEvaluationNote).mockImplementation(async (input) =>
      notesResponse(
        {[input.evaluationItemId]: input.evaluation},
        "saved-revision-1",
      ),
    );
  });

  it("renders the comparison workspace from the public-safe fixture", async () => {
    render(<App />);

    expect(await screen.findByRole("heading", {name: "비교 듣기"})).toBeTruthy();
    expect(screen.getByRole("heading", {level: 1, name: "기술은 사람의 목소리를 더 멀리 전할 수 있어요."})).toBeTruthy();
    expect(screen.getByRole("button", {name: "Fine-tuned 재생"})).toBeTruthy();
    expect(screen.getAllByText("baseline-ko-v1").length).toBeGreaterThan(0);
    expect((screen.getByRole("combobox", {name: "모델 선택"}) as HTMLSelectElement).value)
      .toBe("mdl_11111111111111111111111111111111");
    expect((screen.getByRole("combobox", {name: "체크포인트 선택"}) as HTMLSelectElement).value)
      .toBe("ckp_22222222222222222222222222222222");
  });

  it("filters to English and opens the responsive sample drawer", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    const drawerButton = screen.getByRole("button", {name: "샘플 목록 열기"});
    await user.click(drawerButton);
    expect(drawerButton.getAttribute("aria-expanded")).toBe("true");

    await user.click(screen.getByRole("button", {name: "English"}));
    expect(await screen.findByRole("heading", {level: 1, name: "Technology can carry our voice further."})).toBeTruthy();
    expect(screen.getAllByText("en-0001").length).toBeGreaterThan(0);
  });

  it("reports completed progress and combines evaluation status with language filters", async () => {
    vi.mocked(api.fetchEvaluationNotes).mockResolvedValue(
      notesResponse({
        [FIRST_EVALUATION_ID]: STRUCTURED_KOREAN_EVALUATION,
        [THIRD_EVALUATION_ID]: "기존 영어 메모",
      }),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    const progress = await screen.findByRole("status", {
      name: "평가 진행: 현재 범위 3개 중 1개 완료, 3개 표시",
    });
    expect(progress.textContent).toContain("1 / 3 완료");

    const statusFilter = screen.getByRole("combobox", {
      name: "평가 상태 선택",
    }) as HTMLSelectElement;
    expect(Array.from(statusFilter.options).map((option) => option.textContent)).toEqual([
      "전체",
      "미완료",
      "좋음",
      "보류",
      "제외",
      "메모만/미분류",
    ]);

    await user.selectOptions(statusFilter, "unclassified");
    expect(await screen.findByRole("heading", {
      level: 1,
      name: "Technology can carry our voice further.",
    })).toBeTruthy();
    expect(screen.queryByRole("button", {name: /ko-0128/})).toBeNull();

    await user.click(screen.getByRole("button", {name: "한국어"}));
    expect(screen.getAllByText("일치하는 샘플이 없습니다.").length).toBeGreaterThan(0);
    expect(progress.textContent).toContain("1 / 2 완료");
    expect(progress.textContent).toContain("0개 표시");
    expect(progress.getAttribute("aria-label")).toBe(
      "평가 진행: 현재 범위 2개 중 1개 완료, 0개 표시",
    );

    await user.selectOptions(statusFilter, "unevaluated");
    expect(await screen.findByRole("heading", {
      level: 1,
      name: "따뜻한 목소리는 마음을 움직입니다.",
    })).toBeTruthy();
    expect(progress.textContent).toContain("1 / 2 완료");
    expect(progress.textContent).toContain("1개 표시");
  });

  it("keeps a saved evaluation with one missing rating in the incomplete queue", async () => {
    vi.mocked(api.fetchEvaluationNotes).mockResolvedValue(
      notesResponse({
        [FIRST_EVALUATION_ID]: STRUCTURED_KOREAN_EVALUATION,
        [SECOND_EVALUATION_ID]: {
          decision: "hold",
          ratings: {
            overall: 3,
            speaker_similarity: 2,
            pronunciation_fluency: 3,
            tone_stability: null,
          },
          issue_tags: [],
          note: "",
        },
        [THIRD_EVALUATION_ID]: {
          decision: "good",
          ratings: {
            overall: 4,
            speaker_similarity: 4,
            pronunciation_fluency: 4,
            tone_stability: 4,
          },
          issue_tags: [],
          note: "",
        },
      }),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    const progress = await screen.findByRole("status", {
      name: "평가 진행: 현재 범위 3개 중 2개 완료, 3개 표시",
    });
    await user.selectOptions(
      screen.getByRole("combobox", {name: "평가 상태 선택"}),
      "unevaluated",
    );

    expect(await screen.findByRole("heading", {
      level: 1,
      name: "따뜻한 목소리는 마음을 움직입니다.",
    })).toBeTruthy();
    expect(progress.textContent).toContain("2 / 3 완료");
    expect(progress.textContent).toContain("1개 표시");
    expect(screen.queryByRole("button", {name: /ko-0128/})).toBeNull();
    expect(screen.queryByRole("button", {name: /en-0001/})).toBeNull();
  });

  it("counts only complete evaluations and advances the incomplete queue after save", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    const progress = await screen.findByRole("status", {
      name: "평가 진행: 현재 범위 3개 중 0개 완료, 3개 표시",
    });
    expect(progress.textContent).toContain("0 / 3 완료");
    await user.selectOptions(
      screen.getByRole("combobox", {name: "평가 상태 선택"}),
      "unevaluated",
    );
    await user.click(screen.getByRole("tab", {name: "평가"}));
    expect(screen.getByText("평가를 완료하려면 네 항목을 모두 채워 주세요.")).toBeTruthy();
    await waitFor(() => {
      expect((screen.getByRole("button", {name: "좋음"}) as HTMLButtonElement).disabled)
        .toBe(false);
    });
    await user.click(screen.getByRole("button", {name: "좋음"}));
    await user.click(screen.getByRole("button", {name: "종합 품질 4점"}));
    await user.click(screen.getByRole("button", {name: "내 목소리 유사도 4점"}));
    await user.click(screen.getByRole("button", {name: "발음·유창성 4점"}));
    await user.click(screen.getByRole("button", {name: "톤 안정성 4점"}));

    expect(progress.textContent).toContain("0 / 3 완료");
    expect(screen.getByRole("heading", {
      level: 1,
      name: "기술은 사람의 목소리를 더 멀리 전할 수 있어요.",
    })).toBeTruthy();

    await user.click(screen.getByRole("button", {name: "저장"}));
    await waitFor(() => expect(progress.textContent).toContain("1 / 3 완료"));
    expect(await screen.findByRole("heading", {
      level: 1,
      name: "따뜻한 목소리는 마음을 움직입니다.",
    })).toBeTruthy();
    expect(screen.queryByRole("button", {name: /ko-0128/})).toBeNull();
  });

  it("filters saved first-pass decisions into good, hold, and drop queues", async () => {
    vi.mocked(api.fetchEvaluationNotes).mockResolvedValue(
      notesResponse({
        [FIRST_EVALUATION_ID]: STRUCTURED_KOREAN_EVALUATION,
        [SECOND_EVALUATION_ID]: {
          ...emptyEvaluationEntry(),
          decision: "hold",
        },
        [THIRD_EVALUATION_ID]: {
          ...emptyEvaluationEntry(),
          decision: "drop",
        },
      }),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});
    const statusFilter = await screen.findByRole("combobox", {
      name: "평가 상태 선택",
    });

    await user.selectOptions(statusFilter, "good");
    expect(screen.getByRole("heading", {
      level: 1,
      name: "기술은 사람의 목소리를 더 멀리 전할 수 있어요.",
    })).toBeTruthy();

    await user.selectOptions(statusFilter, "hold");
    expect(screen.getByRole("heading", {
      level: 1,
      name: "따뜻한 목소리는 마음을 움직입니다.",
    })).toBeTruthy();

    await user.selectOptions(statusFilter, "drop");
    expect(screen.getByRole("heading", {
      level: 1,
      name: "Technology can carry our voice further.",
    })).toBeTruthy();
  });

  it("shows language-specific issue tags and keeps the evaluation tab across samples", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    const evaluationTab = screen.getByRole("tab", {name: "평가"});
    await user.click(evaluationTab);
    await screen.findByRole("checkbox", {name: "발음 뭉개짐"});
    expect(screen.queryByRole("checkbox", {name: "콩글리시 발음"})).toBeNull();

    await user.click(screen.getByRole("button", {name: "English"}));
    expect(await screen.findByRole("heading", {
      level: 1,
      name: "Technology can carry our voice further.",
    })).toBeTruthy();
    expect(evaluationTab.getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("checkbox", {name: "콩글리시 발음"})).toBeTruthy();
    expect(screen.getByRole("checkbox", {name: "영어 강세 부자연"})).toBeTruthy();
    expect(screen.getByRole("checkbox", {name: "단어 발음 오류"})).toBeTruthy();
    expect(screen.queryByRole("checkbox", {name: "발음 뭉개짐"})).toBeNull();
  });

  it("supports arrow, Home, and End keyboard navigation between evaluation tabs", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    const detailsTab = screen.getByRole("tab", {name: "세부 정보"});
    const evaluationTab = screen.getByRole("tab", {name: "평가"});
    const detailsPanel = document.getElementById("details-panel");
    const evaluationPanel = document.getElementById("evaluation-panel");
    expect(stylesCss).toMatch(/\.evaluation-panel\[hidden\]\s*\{[^}]*display:\s*none;/);
    expect(window.getComputedStyle(detailsPanel!).display).not.toBe("none");
    expect(window.getComputedStyle(evaluationPanel!).display).toBe("none");
    detailsTab.focus();
    await user.keyboard("{ArrowRight}");
    expect(document.activeElement).toBe(evaluationTab);
    expect(evaluationTab.getAttribute("aria-selected")).toBe("true");
    expect(detailsTab.tabIndex).toBe(-1);
    expect(detailsPanel?.hidden).toBe(true);
    expect(evaluationPanel?.hidden).toBe(false);
    expect(window.getComputedStyle(detailsPanel!).display).toBe("none");
    expect(window.getComputedStyle(evaluationPanel!).display).not.toBe("none");

    await user.keyboard("{Home}");
    expect(document.activeElement).toBe(detailsTab);
    expect(detailsTab.getAttribute("aria-selected")).toBe("true");
    await user.keyboard("{End}");
    expect(document.activeElement).toBe(evaluationTab);
  });

  it("plays one synthetic demo source and exposes the pause state", async () => {
    const user = userEvent.setup();
    render(<App />);
    const play = await screen.findByRole("button", {name: "Fine-tuned 재생"});

    await user.click(play);
    await waitFor(() => {
      expect(screen.getByRole("button", {name: "Fine-tuned 일시 정지"})).toBeTruthy();
    });
  });

  it("stops the previous source when the selected sample changes", async () => {
    const user = userEvent.setup();
    render(<App />);
    const play = await screen.findByRole("button", {name: "Fine-tuned 재생"});
    await user.click(play);
    expect(await screen.findByRole("button", {name: "Fine-tuned 일시 정지"})).toBeTruthy();

    await user.click(screen.getByRole("button", {name: /ko-1042/}));
    expect(await screen.findByRole("button", {name: "Fine-tuned 재생"})).toBeTruthy();
  });

  it("renders a legacy memo after the server normalizes it into a v2 evaluation", async () => {
    vi.mocked(api.fetchEvaluationNotes).mockResolvedValue(
      notesResponse({[FIRST_EVALUATION_ID]: "다른 Mac에서 저장한 메모"}, "server-revision-1"),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    await user.click(screen.getByRole("tab", {name: "평가"}));
    const notes = screen.getByRole("textbox", {name: "평가 메모"}) as HTMLTextAreaElement;
    await waitFor(() => expect(notes.value).toBe("다른 Mac에서 저장한 메모"));
    expect(notes.disabled).toBe(false);
    expect(screen.getByText("서버에 저장된 평가입니다.")).toBeTruthy();
    expect(vi.mocked(api.fetchEvaluationNotes)).toHaveBeenCalledWith(
      CATALOG_ID,
      expect.any(AbortSignal),
    );
  });

  it("saves a structured evaluation only after an explicit click and reports each state", async () => {
    const pending = deferred<ReturnType<typeof notesResponse>>();
    vi.mocked(api.saveEvaluationNote).mockReturnValue(pending.promise);
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    await user.click(screen.getByRole("tab", {name: "평가"}));
    const notes = screen.getByRole("textbox", {name: "평가 메모"}) as HTMLTextAreaElement;
    await waitFor(() => expect(notes.disabled).toBe(false));
    await user.click(screen.getByRole("button", {name: "좋음"}));
    await user.click(screen.getByRole("button", {name: "종합 품질 4점"}));
    await user.click(screen.getByRole("button", {name: "내 목소리 유사도 5점"}));
    await user.click(screen.getByRole("button", {name: "발음·유창성 3점"}));
    await user.click(screen.getByRole("button", {name: "톤 안정성 4점"}));
    await user.click(screen.getByRole("checkbox", {name: "발음 뭉개짐"}));
    await user.type(notes, "자연스러운 억양");
    expect(screen.getByText("저장되지 않은 변경사항이 있습니다.")).toBeTruthy();
    expect(vi.mocked(api.saveEvaluationNote)).not.toHaveBeenCalled();

    const save = screen.getByRole("button", {name: "저장"}) as HTMLButtonElement;
    expect(save.disabled).toBe(false);
    await user.click(save);
    expect(screen.getByRole("button", {name: "저장 중"})).toBeTruthy();
    expect(vi.mocked(api.saveEvaluationNote)).toHaveBeenCalledWith({
      catalogId: CATALOG_ID,
      evaluationItemId: FIRST_EVALUATION_ID,
      evaluation: STRUCTURED_KOREAN_EVALUATION,
      revision: null,
    });

    pending.resolve(
      notesResponse(
        {[FIRST_EVALUATION_ID]: STRUCTURED_KOREAN_EVALUATION},
        "saved-revision-1",
      ),
    );
    expect(await screen.findByText("평가가 저장되었습니다.")).toBeTruthy();
    expect((screen.getByRole("button", {name: "저장"}) as HTMLButtonElement).disabled)
      .toBe(true);
  });

  it("keeps a failed draft and allows an explicit save retry", async () => {
    vi.mocked(api.saveEvaluationNote).mockRejectedValueOnce(
      new api.NotesError("save failed", 503),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    await user.click(screen.getByRole("tab", {name: "평가"}));
    const notes = screen.getByRole("textbox", {name: "평가 메모"}) as HTMLTextAreaElement;
    await waitFor(() => expect(notes.disabled).toBe(false));
    await user.type(notes, "재시도할 메모");
    await user.click(screen.getByRole("button", {name: "저장"}));

    expect(await screen.findByRole("alert")).toHaveProperty(
      "textContent",
      "평가를 저장하지 못했습니다. 다시 저장해 주세요.",
    );
    expect(notes.value).toBe("재시도할 메모");
    const retry = screen.getByRole("button", {name: "다시 저장"}) as HTMLButtonElement;
    expect(retry.disabled).toBe(false);
    await user.click(retry);
    expect(await screen.findByText("평가가 저장되었습니다.")).toBeTruthy();
    expect(vi.mocked(api.saveEvaluationNote)).toHaveBeenCalledTimes(2);
  });

  it("refreshes a conflicting server revision without discarding the local draft", async () => {
    vi.mocked(api.fetchEvaluationNotes)
      .mockResolvedValueOnce(notesResponse())
      .mockResolvedValueOnce(
        notesResponse({[FIRST_EVALUATION_ID]: "다른 Mac의 최신 메모"}, "remote-revision-2"),
      );
    vi.mocked(api.saveEvaluationNote).mockRejectedValueOnce(
      new api.NotesError("conflict", 409, "notes_changed"),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    await user.click(screen.getByRole("tab", {name: "평가"}));
    const notes = screen.getByRole("textbox", {name: "평가 메모"}) as HTMLTextAreaElement;
    await waitFor(() => expect(notes.disabled).toBe(false));
    await user.click(screen.getByRole("button", {name: "보류"}));
    await user.click(screen.getByRole("button", {name: "종합 품질 2점"}));
    await user.click(screen.getByRole("checkbox", {name: "말끝 흐림"}));
    await user.type(notes, "내 로컬 초안");
    await user.click(screen.getByRole("button", {name: "저장"}));

    expect(
      await screen.findByText(
        "다른 기기의 변경을 반영했습니다. 평가를 확인한 뒤 다시 저장해 주세요.",
      ),
    ).toBeTruthy();
    expect(notes.value).toBe("내 로컬 초안");
    expect(screen.getByRole("button", {name: "보류"}).getAttribute("aria-pressed"))
      .toBe("true");
    expect((screen.getByRole("checkbox", {name: "말끝 흐림"}) as HTMLInputElement).checked)
      .toBe(true);
    await user.click(screen.getByRole("button", {name: "다시 저장"}));
    expect(vi.mocked(api.saveEvaluationNote)).toHaveBeenLastCalledWith({
      catalogId: CATALOG_ID,
      evaluationItemId: FIRST_EVALUATION_ID,
      evaluation: {
        ...emptyEvaluationEntry(),
        decision: "hold",
        ratings: {...emptyEvaluationEntry().ratings, overall: 2},
        issue_tags: ["ending_slurred"],
        note: "내 로컬 초안",
      },
      revision: "remote-revision-2",
    });
    expect(await screen.findByText("평가가 저장되었습니다.")).toBeTruthy();
  });

  it("prevents overlapping saves when the selected sample changes", async () => {
    const pending = deferred<ReturnType<typeof notesResponse>>();
    vi.mocked(api.saveEvaluationNote)
      .mockReturnValueOnce(pending.promise)
      .mockImplementationOnce(async (input) =>
        notesResponse({[input.evaluationItemId]: input.evaluation}, "saved-revision-2"),
      );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    await user.click(screen.getByRole("tab", {name: "평가"}));
    const firstNotes = screen.getByRole("textbox", {name: "평가 메모"});
    await waitFor(() => expect((firstNotes as HTMLTextAreaElement).disabled).toBe(false));
    await user.type(firstNotes, "첫 메모");
    await user.click(screen.getByRole("button", {name: "저장"}));

    await user.click(screen.getByRole("button", {name: /ko-1042/}));
    await user.click(screen.getByRole("tab", {name: "평가"}));
    const secondNotes = screen.getByRole("textbox", {name: "평가 메모"});
    await user.type(secondNotes, "두 번째 메모");
    expect((screen.getByRole("button", {name: "저장"}) as HTMLButtonElement).disabled)
      .toBe(true);
    expect(vi.mocked(api.saveEvaluationNote)).toHaveBeenCalledTimes(1);

    pending.resolve(notesResponse({[FIRST_EVALUATION_ID]: "첫 메모"}, "saved-revision-1"));
    await waitFor(() => {
      expect((screen.getByRole("button", {name: "저장"}) as HTMLButtonElement).disabled)
        .toBe(false);
    });
    await user.click(screen.getByRole("button", {name: "저장"}));
    expect(vi.mocked(api.saveEvaluationNote)).toHaveBeenCalledTimes(2);
  });

  it("blocks editing when the catalog changed while saving", async () => {
    vi.mocked(api.saveEvaluationNote).mockRejectedValueOnce(
      new api.NotesError("catalog changed", 409, "catalog_changed"),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    await user.click(screen.getByRole("tab", {name: "평가"}));
    const notes = screen.getByRole("textbox", {name: "평가 메모"}) as HTMLTextAreaElement;
    await waitFor(() => expect(notes.disabled).toBe(false));
    await user.type(notes, "보존할 로컬 초안");
    await user.click(screen.getByRole("button", {name: "저장"}));

    expect(await screen.findByText("샘플 목록이 바뀌었습니다.")).toBeTruthy();
    expect(screen.getByRole("button", {name: "페이지 새로고침"})).toBeTruthy();
    expect(notes.disabled).toBe(true);
    expect((screen.getByRole("button", {name: "저장 불가"}) as HTMLButtonElement).disabled)
      .toBe(true);
  });

  it("does not claim a conflict refresh succeeded when the refresh fails", async () => {
    vi.mocked(api.fetchEvaluationNotes)
      .mockResolvedValueOnce(notesResponse())
      .mockRejectedValueOnce(new api.NotesError("refresh failed", 503, "notes_unavailable"));
    vi.mocked(api.saveEvaluationNote).mockRejectedValueOnce(
      new api.NotesError("conflict", 409, "notes_changed"),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    await user.click(screen.getByRole("tab", {name: "평가"}));
    const notes = screen.getByRole("textbox", {name: "평가 메모"});
    await waitFor(() => expect((notes as HTMLTextAreaElement).disabled).toBe(false));
    await user.type(notes, "유지할 초안");
    await user.click(screen.getByRole("button", {name: "저장"}));

    expect(await screen.findByText("평가를 저장하지 못했습니다. 다시 저장해 주세요."))
      .toBeTruthy();
    expect(screen.queryByText(/다른 기기의 변경을 반영했습니다/)).toBeNull();
  });

  it("shows a notes load error and reloads the server copy on demand", async () => {
    vi.mocked(api.fetchEvaluationNotes)
      .mockRejectedValueOnce(new api.NotesError("load failed", 503))
      .mockResolvedValueOnce(
        notesResponse({[FIRST_EVALUATION_ID]: "복구된 서버 메모"}, "server-revision-2"),
      );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    await user.click(screen.getByRole("tab", {name: "평가"}));
    expect(await screen.findByText("서버 평가를 불러올 수 없습니다.")).toBeTruthy();
    const notes = screen.getByRole("textbox", {name: "평가 메모"}) as HTMLTextAreaElement;
    expect(notes.disabled).toBe(true);
    await user.click(screen.getByRole("button", {name: "다시 불러오기"}));
    await waitFor(() => expect(notes.value).toBe("복구된 서버 메모"));
    expect(notes.disabled).toBe(false);
    expect(vi.mocked(api.fetchEvaluationNotes)).toHaveBeenCalledTimes(2);
  });

  it("offers a page reload when the catalog changes during the initial evaluation load", async () => {
    vi.mocked(api.fetchEvaluationNotes).mockRejectedValueOnce(
      new api.NotesError("catalog changed", 409, "catalog_changed"),
    );
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    await user.click(screen.getByRole("tab", {name: "평가"}));
    expect(await screen.findByText("샘플 목록이 바뀌었습니다.")).toBeTruthy();
    expect(screen.getByRole("button", {name: "페이지 새로고침"})).toBeTruthy();
    expect(screen.queryByText("서버 평가를 불러올 수 없습니다.")).toBeNull();
    expect(
      (screen.getByRole("textbox", {name: "평가 메모"}) as HTMLTextAreaElement)
        .disabled,
    ).toBe(true);
  });

  it("keeps unsaved drafts when switching between evaluation samples", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    await user.click(screen.getByRole("tab", {name: "평가"}));
    const notes = screen.getByRole("textbox", {name: "평가 메모"}) as HTMLTextAreaElement;
    await waitFor(() => expect(notes.disabled).toBe(false));
    await user.type(notes, "아직 저장하지 않은 메모");

    await user.click(screen.getByRole("button", {name: /ko-1042/}));
    expect(screen.getByRole("tab", {name: "평가"}).getAttribute("aria-selected"))
      .toBe("true");
    await user.click(screen.getByRole("button", {name: /ko-0128/}));
    expect(screen.getByRole("tab", {name: "평가"}).getAttribute("aria-selected"))
      .toBe("true");
    expect((screen.getByRole("textbox", {name: "평가 메모"}) as HTMLTextAreaElement).value)
      .toBe("아직 저장하지 않은 메모");
  });

  it("removes a closed mobile drawer from focus order and restores menu focus", async () => {
    vi.stubGlobal("matchMedia", vi.fn(() => ({
      matches: true,
      media: "(max-width: 900px)",
      onchange: null,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(() => true),
    })));
    const user = userEvent.setup();
    render(<App />);
    await screen.findByRole("heading", {name: "비교 듣기"});

    const menu = screen.getByRole("button", {name: "샘플 목록 열기"});
    const closedDrawer = document.getElementById("sample-rail");
    if (!closedDrawer) throw new Error("sample rail is missing");
    expect(closedDrawer.hasAttribute("inert")).toBe(true);

    await user.click(menu);
    const openDrawer = screen.getByRole("dialog", {name: "평가 샘플"});
    const close = within(openDrawer).getByRole("button", {name: "샘플 목록 닫기"});
    const evaluationStatus = within(openDrawer).getByRole("combobox", {
      name: "평가 상태 선택",
    }) as HTMLSelectElement;
    expect(document.activeElement).toBe(close);
    expect(closedDrawer.hasAttribute("inert")).toBe(false);
    await waitFor(() => expect(evaluationStatus.disabled).toBe(false));
    expect(within(openDrawer).getByText("0 / 3 완료")).toBeTruthy();

    await user.click(close);
    expect(document.activeElement).toBe(menu);
    expect(closedDrawer.hasAttribute("inert")).toBe(true);
  });
});
