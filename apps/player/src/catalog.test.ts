import publicFixture from "../../../fixtures/public/t07-player-catalog.public.json";
import {describe, expect, it} from "vitest";

import {isPlayerCatalog} from "../shared/contracts";
import {groupCatalog} from "./catalog";

type MutableRecord = Record<string, any>;
type Path = Array<string | number>;

function cloneFixture(): MutableRecord {
  return structuredClone(publicFixture) as MutableRecord;
}

function mutated(mutation: (catalog: MutableRecord) => void): MutableRecord {
  const catalog = cloneFixture();
  mutation(catalog);
  return catalog;
}

function valueAt(root: MutableRecord, path: Path): any {
  let value: any = root;
  for (const part of path) value = value[part];
  return value;
}

function setAt(root: MutableRecord, path: Path, value: any): void {
  const parent = valueAt(root, path.slice(0, -1));
  parent[path.at(-1)!] = value;
}

function deleteAt(root: MutableRecord, path: Path): void {
  const parent = valueAt(root, path.slice(0, -1));
  delete parent[path.at(-1)!];
}

function id(prefix: string, character: string): string {
  return `${prefix}_${character.repeat(32)}`;
}

function appendCandidate(
  catalog: MutableRecord,
  sourceIndex: number,
  uniqueCharacter: string,
): MutableRecord {
  const artifacts = catalog.artifacts as MutableRecord[];
  const candidate = structuredClone(artifacts[sourceIndex]) as MutableRecord;
  candidate.artifact_id = id("syn", uniqueCharacter);
  candidate.generated_audio.object_id = id("obj", uniqueCharacter);
  candidate.playback_audio.object_id = id("obj", uniqueCharacter);
  artifacts.push(candidate);
  return candidate;
}

const artifactFields = [
  "schema_version",
  "artifact_id",
  "run_id",
  "evaluation_item_id",
  "sample_id",
  "variant",
  "model",
  "checkpoint",
  "language",
  "text",
  "reference",
  "generated_audio",
  "playback_audio",
  "settings",
  "metrics",
];
const audioFields = [
  "object_id",
  "sha256",
  "byte_size",
  "media_type",
  "codec",
  "sample_rate_hz",
  "channels",
  "sample_width_bits",
  "frame_count",
  "duration_ms",
];
const settingsFields = [
  "config_id",
  "config_sha256",
  "conditioning_mode",
  "seed",
  "temperature",
  "top_p",
  "top_k",
  "repetition_penalty",
  "guidance_scale",
  "max_new_tokens",
  "inference_steps",
  "speed",
  "precision",
  "streaming",
];

describe("player catalog", () => {
  it("accepts the public fixture and groups its listening samples", () => {
    expect(isPlayerCatalog(publicFixture)).toBe(true);
    if (!isPlayerCatalog(publicFixture)) throw new Error("fixture is invalid");

    const samples = groupCatalog(publicFixture);
    expect(samples).toHaveLength(3);
    expect(samples[0].sampleId).toBe("ko-0128");
    expect(samples[0].artifacts.map((artifact) => artifact.variant)).toEqual([
      "zero_shot",
      "fine_tuned",
    ]);
  });

  it("accepts WAV canonical audio while keeping Opus playback audio", () => {
    const catalog = mutated((copy) => {
      setAt(copy, ["artifacts", 0, "generated_audio", "object_id"], id("obj", "4"));
      setAt(copy, ["artifacts", 0, "generated_audio", "media_type"], "audio/wav");
      setAt(copy, ["artifacts", 0, "generated_audio", "codec"], "pcm_s16le");
      setAt(copy, ["artifacts", 0, "generated_audio", "sample_width_bits"], 16);
    });
    expect(isPlayerCatalog(catalog)).toBe(true);
  });

  it("accepts multiple fine-tuned checkpoints for one model and evaluation item", () => {
    const catalog = mutated((copy) => {
      const candidate = appendCandidate(copy, 1, "4");
      candidate.checkpoint.checkpoint_id = id("ckp", "4");
      candidate.checkpoint.display_name = "Qwen3-TTS Alternate";
    });
    expect(isPlayerCatalog(catalog)).toBe(true);
  });

  it("requires every schema field at every nesting level", () => {
    const requiredPaths: Path[] = [
      ["schema_version"],
      ["catalog_id"],
      ["artifacts"],
      ...artifactFields.map((field) => ["artifacts", 0, field] as Path),
      ...["model_id", "family", "display_name"].map(
        (field) => ["artifacts", 0, "model", field] as Path,
      ),
      ...["checkpoint_id", "kind", "display_name", "training_step", "epoch"].map(
        (field) => ["artifacts", 0, "checkpoint", field] as Path,
      ),
      ...["text_id", "content"].map(
        (field) => ["artifacts", 0, "text", field] as Path,
      ),
      ...["reference_id", "language", "transcript", "audio", "playback_audio"].map(
        (field) => ["artifacts", 0, "reference", field] as Path,
      ),
      ...audioFields.flatMap((field) => [
        ["artifacts", 0, "reference", "audio", field] as Path,
        ["artifacts", 0, "reference", "playback_audio", field] as Path,
        ["artifacts", 0, "generated_audio", field] as Path,
        ["artifacts", 0, "playback_audio", field] as Path,
      ]),
      ["artifacts", 0, "reference", "playback_audio", "source_audio_sha256"],
      ["artifacts", 0, "playback_audio", "source_audio_sha256"],
      ...settingsFields.map(
        (field) => ["artifacts", 0, "settings", field] as Path,
      ),
      ...[
        "metric_profile_id",
        "metric_profile_sha256",
        "cer",
        "wer",
        "speaker_similarity",
      ].map((field) => ["artifacts", 0, "metrics", field] as Path),
    ];

    for (const path of requiredPaths) {
      const catalog = mutated((copy) => deleteAt(copy, path));
      expect(isPlayerCatalog(catalog), path.join(".")).toBe(false);
    }
  });

  it("rejects unknown fields at every object boundary", () => {
    const objectPaths: Path[] = [
      [],
      ["artifacts", 0],
      ["artifacts", 0, "model"],
      ["artifacts", 0, "checkpoint"],
      ["artifacts", 0, "text"],
      ["artifacts", 0, "reference"],
      ["artifacts", 0, "reference", "audio"],
      ["artifacts", 0, "reference", "playback_audio"],
      ["artifacts", 0, "generated_audio"],
      ["artifacts", 0, "playback_audio"],
      ["artifacts", 0, "settings"],
      ["artifacts", 0, "metrics"],
    ];

    for (const path of objectPaths) {
      const catalog = mutated((copy) => {
        const target = path.length === 0 ? copy : valueAt(copy, path);
        target.storage_url = "https://example.invalid/private";
      });
      expect(isPlayerCatalog(catalog), path.join(".") || "catalog").toBe(false);
    }
  });

  it("validates every identifier and digest pattern", () => {
    const identifierPaths: Path[] = [
      ["catalog_id"],
      ["artifacts", 0, "artifact_id"],
      ["artifacts", 0, "run_id"],
      ["artifacts", 0, "evaluation_item_id"],
      ["artifacts", 0, "model", "model_id"],
      ["artifacts", 0, "checkpoint", "checkpoint_id"],
      ["artifacts", 0, "text", "text_id"],
      ["artifacts", 0, "reference", "reference_id"],
      ["artifacts", 0, "reference", "audio", "object_id"],
      ["artifacts", 0, "reference", "playback_audio", "object_id"],
      ["artifacts", 0, "generated_audio", "object_id"],
      ["artifacts", 0, "playback_audio", "object_id"],
      ["artifacts", 0, "settings", "config_id"],
      ["artifacts", 0, "metrics", "metric_profile_id"],
    ];
    const digestPaths: Path[] = [
      ["artifacts", 0, "reference", "audio", "sha256"],
      ["artifacts", 0, "reference", "playback_audio", "sha256"],
      ["artifacts", 0, "generated_audio", "sha256"],
      ["artifacts", 0, "playback_audio", "sha256"],
      ["artifacts", 0, "reference", "playback_audio", "source_audio_sha256"],
      ["artifacts", 0, "playback_audio", "source_audio_sha256"],
      ["artifacts", 0, "settings", "config_sha256"],
      ["artifacts", 0, "metrics", "metric_profile_sha256"],
    ];

    for (const path of identifierPaths) {
      expect(
        isPlayerCatalog(mutated((copy) => setAt(copy, path, "BAD_ID"))),
        path.join("."),
      ).toBe(false);
    }
    for (const path of digestPaths) {
      expect(
        isPlayerCatalog(mutated((copy) => setAt(copy, path, "A".repeat(64)))),
        path.join("."),
      ).toBe(false);
    }
  });

  it.each([
    ["invalid model family", ["artifacts", 0, "model", "family"], "Qwen/TTS"],
    ["one-character model family", ["artifacts", 0, "model", "family"], "q"],
    ["empty model label", ["artifacts", 0, "model", "display_name"], ""],
    ["leading-space model label", ["artifacts", 0, "model", "display_name"], " Qwen"],
    ["trailing-space model label", ["artifacts", 0, "model", "display_name"], "Qwen "],
    ["overlong model label", ["artifacts", 0, "model", "display_name"], "a".repeat(101)],
    ["URL in model label", ["artifacts", 0, "model", "display_name"], "https://host"],
    ["uppercase URL in model label", ["artifacts", 0, "model", "display_name"], "HTTPS://host"],
    ["path in checkpoint label", ["artifacts", 0, "checkpoint", "display_name"], "a/b"],
    ["backslash in checkpoint label", ["artifacts", 0, "checkpoint", "display_name"], "a\\b"],
    ["query in checkpoint label", ["artifacts", 0, "checkpoint", "display_name"], "name?x"],
    ["bidi control in checkpoint label", ["artifacts", 0, "checkpoint", "display_name"], "a\u202Eb"],
    ["blank text", ["artifacts", 0, "text", "content"], "   "],
    ["multiline text", ["artifacts", 0, "text", "content"], "line one\nline two"],
    ["overlong text", ["artifacts", 0, "text", "content"], "가".repeat(1_001)],
  ] as Array<[string, Path, any]>)("rejects %s", (_name, path, invalidValue) => {
    expect(isPlayerCatalog(mutated((copy) => setAt(copy, path, invalidValue)))).toBe(false);
  });

  it.each([
    ["zero byte size", ["byte_size"], 0],
    ["fractional byte size", ["byte_size"], 1.5],
    ["oversized generated object", ["byte_size"], 104_857_601],
    ["unknown media type", ["media_type"], "audio/mpeg"],
    ["codec/media mismatch", ["codec"], "pcm_s16le"],
    ["low sample rate", ["sample_rate_hz"], 7_999],
    ["high sample rate", ["sample_rate_hz"], 192_001],
    ["fractional sample rate", ["sample_rate_hz"], 48_000.5],
    ["zero channels", ["channels"], 0],
    ["too many channels", ["channels"], 3],
    ["fractional channels", ["channels"], 1.5],
    ["Opus sample width", ["sample_width_bits"], 16],
    ["zero frames", ["frame_count"], 0],
    ["too many frames", ["frame_count"], 57_600_001],
    ["fractional frames", ["frame_count"], 192_000.5],
    ["zero duration", ["duration_ms"], 0],
    ["too long duration", ["duration_ms"], 300_001],
    ["fractional duration", ["duration_ms"], 4_000.5],
    ["duration/frame mismatch", ["duration_ms"], 4_001],
  ] as Array<[string, Path, any]>)
  ("rejects audio with %s", (_name, suffix, invalidValue) => {
    const path = ["artifacts", 0, "generated_audio", ...suffix];
    expect(isPlayerCatalog(mutated((copy) => setAt(copy, path, invalidValue)))).toBe(false);
  });

  it("enforces the tighter reference and playback audio profiles", () => {
    const cases: Array<(copy: MutableRecord) => void> = [
      (copy) => setAt(copy, ["artifacts", 0, "reference", "audio", "byte_size"], 52_428_801),
      (copy) => {
        setAt(copy, ["artifacts", 0, "reference", "audio", "frame_count"], 2_880_048);
        setAt(copy, ["artifacts", 0, "reference", "audio", "duration_ms"], 60_001);
      },
      (copy) => {
        setAt(copy, ["artifacts", 0, "playback_audio", "media_type"], "audio/wav");
        setAt(copy, ["artifacts", 0, "playback_audio", "codec"], "pcm_s16le");
        setAt(copy, ["artifacts", 0, "playback_audio", "sample_width_bits"], 16);
      },
      (copy) => {
        setAt(copy, ["artifacts", 0, "playback_audio", "sample_rate_hz"], 24_000);
        setAt(copy, ["artifacts", 0, "playback_audio", "frame_count"], 96_000);
      },
      (copy) => setAt(copy, ["artifacts", 0, "playback_audio", "channels"], 2),
      (copy) => {
        setAt(copy, ["artifacts", 0, "playback_audio", "frame_count"], 14_400_001);
        setAt(copy, ["artifacts", 0, "playback_audio", "duration_ms"], 300_000);
      },
      (copy) => {
        setAt(copy, ["artifacts", 0, "reference", "playback_audio", "sample_rate_hz"], 44_100);
        setAt(copy, ["artifacts", 0, "reference", "playback_audio", "frame_count"], 176_400);
      },
      (copy) => setAt(copy, ["artifacts", 0, "reference", "playback_audio", "channels"], 2),
      (copy) => {
        setAt(copy, ["artifacts", 0, "reference", "playback_audio", "frame_count"], 2_880_001);
        setAt(copy, ["artifacts", 0, "reference", "playback_audio", "duration_ms"], 60_000);
      },
    ];

    for (const mutation of cases) {
      const catalog = mutated((copy) => {
        copy.artifacts = [copy.artifacts[0]];
        mutation(copy);
      });
      expect(isPlayerCatalog(catalog)).toBe(false);
    }
  });

  it("limits Opus canonical audio to supported clock rates", () => {
    const catalog = mutated((copy) => {
      setAt(copy, ["artifacts", 0, "generated_audio", "object_id"], id("obj", "4"));
      setAt(copy, ["artifacts", 0, "generated_audio", "sample_rate_hz"], 44_100);
      setAt(copy, ["artifacts", 0, "generated_audio", "frame_count"], 176_400);
    });
    expect(isPlayerCatalog(catalog)).toBe(false);
  });

  it.each([
    ["negative training step", ["checkpoint", "training_step"], -1],
    ["fractional training step", ["checkpoint", "training_step"], 1.5],
    ["unsafe training step", ["checkpoint", "training_step"], Number.MAX_SAFE_INTEGER + 1],
    ["negative epoch", ["checkpoint", "epoch"], -0.1],
    ["non-finite epoch", ["checkpoint", "epoch"], Number.NaN],
    ["unsafe epoch", ["checkpoint", "epoch"], Number.MAX_SAFE_INTEGER + 1],
    ["conditioning mode", ["settings", "conditioning_mode"], "prompt"],
    ["negative seed", ["settings", "seed"], -1],
    ["oversized seed", ["settings", "seed"], 4_294_967_296],
    ["fractional seed", ["settings", "seed"], 1.5],
    ["zero temperature", ["settings", "temperature"], 0],
    ["high temperature", ["settings", "temperature"], 5.01],
    ["non-finite temperature", ["settings", "temperature"], Number.NaN],
    ["zero top-p", ["settings", "top_p"], 0],
    ["high top-p", ["settings", "top_p"], 1.01],
    ["negative top-k", ["settings", "top_k"], -1],
    ["high top-k", ["settings", "top_k"], 100_001],
    ["fractional top-k", ["settings", "top_k"], 1.5],
    ["zero repetition penalty", ["settings", "repetition_penalty"], 0],
    ["high repetition penalty", ["settings", "repetition_penalty"], 10.01],
    ["negative guidance", ["settings", "guidance_scale"], -0.1],
    ["high guidance", ["settings", "guidance_scale"], 100.01],
    ["zero token limit", ["settings", "max_new_tokens"], 0],
    ["high token limit", ["settings", "max_new_tokens"], 1_000_001],
    ["fractional token limit", ["settings", "max_new_tokens"], 1.5],
    ["zero inference steps", ["settings", "inference_steps"], 0],
    ["high inference steps", ["settings", "inference_steps"], 10_001],
    ["fractional inference steps", ["settings", "inference_steps"], 1.5],
    ["low speed", ["settings", "speed"], 0.24],
    ["high speed", ["settings", "speed"], 4.01],
    ["non-finite speed", ["settings", "speed"], Number.POSITIVE_INFINITY],
    ["precision", ["settings", "precision"], "fp8"],
    ["streaming", ["settings", "streaming"], true],
  ] as Array<[string, Path, any]>)
  ("rejects invalid %s", (_name, suffix, invalidValue) => {
    const path = ["artifacts", 0, ...suffix];
    expect(isPlayerCatalog(mutated((copy) => setAt(copy, path, invalidValue)))).toBe(false);
  });

  it("enforces language, metric, sample, and checkpoint conditionals", () => {
    const cases: Array<(copy: MutableRecord) => void> = [
      (copy) => setAt(copy, ["artifacts", 0, "language"], "fr-FR"),
      (copy) => setAt(copy, ["artifacts", 0, "sample_id"], "en-0128"),
      (copy) => setAt(copy, ["artifacts", 0, "metrics", "wer"], 0.1),
      (copy) => setAt(copy, ["artifacts", 4, "sample_id"], "ko-0001"),
      (copy) => setAt(copy, ["artifacts", 4, "metrics", "cer"], 0.1),
      (copy) => setAt(copy, ["artifacts", 0, "checkpoint", "kind"], "lora"),
      (copy) => setAt(copy, ["artifacts", 1, "checkpoint", "kind"], "base"),
      (copy) => setAt(copy, ["artifacts", 0, "metrics", "cer"], -0.01),
      (copy) => setAt(copy, ["artifacts", 0, "metrics", "speaker_similarity"], -1.01),
      (copy) => setAt(copy, ["artifacts", 0, "metrics", "speaker_similarity"], 1.01),
      (copy) => setAt(copy, ["artifacts", 0, "metrics", "speaker_similarity"], Number.NaN),
    ];
    for (const mutation of cases) {
      expect(isPlayerCatalog(mutated(mutation))).toBe(false);
    }
  });

  it("enforces catalog size and globally unique artifact and candidate audio IDs", () => {
    expect(isPlayerCatalog(mutated((copy) => { copy.artifacts = []; }))).toBe(false);
    expect(isPlayerCatalog(mutated((copy) => {
      copy.artifacts = Array.from({length: 10_001}, () => copy.artifacts[0]);
    }))).toBe(false);
    expect(isPlayerCatalog(mutated((copy) => {
      copy.artifacts[1].artifact_id = copy.artifacts[0].artifact_id;
    }))).toBe(false);
    expect(isPlayerCatalog(mutated((copy) => {
      copy.artifacts[1].generated_audio = structuredClone(copy.artifacts[0].generated_audio);
    }))).toBe(false);
    expect(isPlayerCatalog(mutated((copy) => {
      copy.artifacts[1].playback_audio = structuredClone(copy.artifacts[0].playback_audio);
    }))).toBe(false);
  });

  it("accepts a zero-shot baseline before fine-tuning and rejects fine-tuned-only groups", () => {
    expect(isPlayerCatalog(mutated((copy) => {
      copy.artifacts = copy.artifacts.filter(
        (artifact: MutableRecord) => artifact.variant === "zero_shot",
      );
    }))).toBe(true);
    expect(isPlayerCatalog(mutated((copy) => {
      copy.artifacts = copy.artifacts.filter(
        (artifact: MutableRecord) => artifact.variant === "fine_tuned",
      );
    }))).toBe(false);
  });

  it("requires every fine-tuned model to have a zero-shot candidate in its group", () => {
    const splitModels = mutated((copy) => {
      copy.artifacts = copy.artifacts.slice(0, 2);
      copy.artifacts[1].model.model_id = id("mdl", "4");
      copy.artifacts[1].model.display_name = "Other fine-tuned model";
      copy.artifacts[1].checkpoint.checkpoint_id = id("ckp", "4");
    });
    expect(isPlayerCatalog(splitModels)).toBe(false);

    const zeroOnlyBaseline = mutated((copy) => {
      const candidate = appendCandidate(copy, 0, "4");
      candidate.model.model_id = id("mdl", "4");
      candidate.model.family = "other_tts";
      candidate.model.display_name = "Other zero-shot model";
      candidate.checkpoint.checkpoint_id = id("ckp", "4");
      candidate.checkpoint.display_name = "Other base";
    });
    expect(isPlayerCatalog(zeroOnlyBaseline)).toBe(true);
  });

  it("binds every playback rendition to its canonical source and duration", () => {
    expect(isPlayerCatalog(mutated((copy) => {
      copy.artifacts[0].playback_audio.source_audio_sha256 = "d".repeat(64);
    }))).toBe(false);

    expect(isPlayerCatalog(mutated((copy) => {
      copy.artifacts[0].playback_audio.frame_count = 196_848;
      copy.artifacts[0].playback_audio.duration_ms = 4_101;
    }))).toBe(false);

    expect(isPlayerCatalog(mutated((copy) => {
      copy.artifacts[0].generated_audio.sha256 =
        copy.artifacts[0].reference.audio.sha256;
      copy.artifacts[0].playback_audio.source_audio_sha256 =
        copy.artifacts[0].reference.audio.sha256;
    }))).toBe(false);
  });

  it("never permits generated and reference objects to alias", () => {
    const paths: Path[] = [
      ["artifacts", 0, "generated_audio", "object_id"],
      ["artifacts", 0, "playback_audio", "object_id"],
    ];
    const referenceIds = [
      publicFixture.artifacts[0].reference.audio.object_id,
      publicFixture.artifacts[0].reference.playback_audio.object_id,
    ];
    for (const path of paths) {
      for (const referenceId of referenceIds) {
        expect(
          isPlayerCatalog(mutated((copy) => setAt(copy, path, referenceId))),
        ).toBe(false);
      }
    }

    expect(isPlayerCatalog(mutated((copy) => {
      copy.artifacts[2].generated_audio.object_id =
        copy.artifacts[0].reference.audio.object_id;
    }))).toBe(false);

    expect(isPlayerCatalog(mutated((copy) => {
      const otherReference = copy.artifacts[2].reference;
      copy.artifacts[0].generated_audio = {
        ...structuredClone(otherReference.audio),
        object_id: id("obj", "4"),
      };
      copy.artifacts[0].playback_audio = {
        ...structuredClone(otherReference.playback_audio),
        object_id: id("obj", "5"),
      };
    }))).toBe(false);
  });

  it("requires evaluation-group sample, language, text, reference, and metric consistency", () => {
    const cases: Array<(copy: MutableRecord) => void> = [
      (copy) => setAt(copy, ["artifacts", 1, "sample_id"], "ko-9999"),
      (copy) => {
        setAt(copy, ["artifacts", 1, "language"], "en-US");
        setAt(copy, ["artifacts", 1, "sample_id"], "en-9999");
      },
      (copy) => setAt(copy, ["artifacts", 1, "text", "content"], "유효하지만 다른 문장"),
      (copy) => setAt(copy, ["artifacts", 1, "reference", "reference_id"], id("ref", "f")),
      (copy) => setAt(copy, ["artifacts", 1, "metrics", "metric_profile_id"], id("met", "f")),
      (copy) => setAt(copy, ["artifacts", 1, "metrics", "metric_profile_sha256"], "d".repeat(64)),
    ];
    for (const mutation of cases) {
      expect(isPlayerCatalog(mutated(mutation))).toBe(false);
    }
  });

  it("rejects ambiguous zero-shot and fine-tuned candidates", () => {
    expect(isPlayerCatalog(mutated((copy) => {
      appendCandidate(copy, 0, "4");
    }))).toBe(false);

    expect(isPlayerCatalog(mutated((copy) => {
      appendCandidate(copy, 1, "4");
    }))).toBe(false);
  });

  it("keeps repeated model, checkpoint, and metric-profile metadata stable", () => {
    const cases: Array<(copy: MutableRecord) => void> = [
      (copy) => setAt(copy, ["artifacts", 2, "model", "family"], "other_family"),
      (copy) => setAt(copy, ["artifacts", 2, "model", "display_name"], "Other label"),
      (copy) => setAt(copy, ["artifacts", 2, "checkpoint", "display_name"], "Other base"),
      (copy) => setAt(copy, ["artifacts", 2, "checkpoint", "training_step"], 10),
      (copy) => setAt(copy, ["artifacts", 2, "checkpoint", "checkpoint_id"], id("ckp", "4")),
      (copy) => {
        setAt(copy, ["artifacts", 2, "metrics", "metric_profile_sha256"], "d".repeat(64));
        setAt(copy, ["artifacts", 3, "metrics", "metric_profile_sha256"], "d".repeat(64));
      },
    ];
    for (const mutation of cases) {
      expect(isPlayerCatalog(mutated(mutation))).toBe(false);
    }
  });

  it("keeps opaque identifiers bound to one immutable meaning", () => {
    const cases: Array<(copy: MutableRecord) => void> = [
      (copy) => {
        setAt(copy, ["artifacts", 2, "sample_id"], "ko-0128");
        setAt(copy, ["artifacts", 3, "sample_id"], "ko-0128");
      },
      (copy) => {
        const firstTextId = valueAt(copy, ["artifacts", 0, "text", "text_id"]);
        setAt(copy, ["artifacts", 2, "text", "text_id"], firstTextId);
        setAt(copy, ["artifacts", 3, "text", "text_id"], firstTextId);
      },
      (copy) => {
        const firstReferenceId = valueAt(copy, ["artifacts", 0, "reference", "reference_id"]);
        setAt(copy, ["artifacts", 2, "reference", "reference_id"], firstReferenceId);
        setAt(copy, ["artifacts", 3, "reference", "reference_id"], firstReferenceId);
      },
      (copy) => setAt(copy, ["artifacts", 2, "settings", "config_sha256"], "d".repeat(64)),
      (copy) => setAt(copy, ["artifacts", 2, "model", "model_id"], id("mdl", "4")),
    ];
    for (const mutation of cases) {
      expect(isPlayerCatalog(mutated(mutation))).toBe(false);
    }
  });
});
