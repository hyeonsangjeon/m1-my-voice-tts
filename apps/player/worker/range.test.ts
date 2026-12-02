// @vitest-environment node

import {describe, expect, it} from "vitest";

import {parseSingleByteRange, RangeNotSatisfiable} from "./range";

describe("single byte range parser", () => {
  it.each([
    ["bytes=0-9", 100, {start: 0, end: 9, offset: 0, length: 10}],
    ["bytes=90-", 100, {start: 90, end: 99, offset: 90, length: 10}],
    ["bytes=-10", 100, {start: 90, end: 99, offset: 90, length: 10}],
    ["bytes=95-200", 100, {start: 95, end: 99, offset: 95, length: 5}],
  ])("parses %s", (header, size, expected) => {
    expect(parseSingleByteRange(header, size)).toEqual(expected);
  });

  it.each(["bytes=", "bytes=100-101", "bytes=8-2", "bytes=0-1,4-5", "items=0-1"])(
    "rejects malformed or unsatisfiable %s",
    (header) => {
      expect(() => parseSingleByteRange(header, 100)).toThrow(RangeNotSatisfiable);
    },
  );
});
