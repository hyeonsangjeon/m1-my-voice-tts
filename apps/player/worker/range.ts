export interface ParsedByteRange {
  start: number;
  end: number;
  offset: number;
  length: number;
}

export class RangeNotSatisfiable extends Error {
  constructor() {
    super("Range not satisfiable");
    this.name = "RangeNotSatisfiable";
  }
}

const RANGE_PATTERN = /^bytes=(\d*)-(\d*)$/;

export function parseSingleByteRange(
  headerValue: string,
  size: number,
): ParsedByteRange {
  if (!Number.isSafeInteger(size) || size <= 0 || headerValue.includes(",")) {
    throw new RangeNotSatisfiable();
  }

  const match = RANGE_PATTERN.exec(headerValue.trim());
  if (!match || (!match[1] && !match[2])) {
    throw new RangeNotSatisfiable();
  }

  const startText = match[1];
  const endText = match[2];
  let start: number;
  let end: number;

  if (!startText) {
    const suffixLength = Number(endText);
    if (!Number.isSafeInteger(suffixLength) || suffixLength <= 0) {
      throw new RangeNotSatisfiable();
    }
    start = Math.max(0, size - suffixLength);
    end = size - 1;
  } else {
    start = Number(startText);
    end = endText ? Number(endText) : size - 1;
    if (
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      start < 0 ||
      start >= size ||
      end < start
    ) {
      throw new RangeNotSatisfiable();
    }
    end = Math.min(end, size - 1);
  }

  return {
    start,
    end,
    offset: start,
    length: end - start + 1,
  };
}
