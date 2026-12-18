import assert from "node:assert/strict";
import test from "node:test";

import { formatBytes, formatTime, includesTime } from "../src/format.ts";

test("time labels use whole seconds and include hours when needed", () => {
  assert.equal(formatTime(65.8), "1:05");
  assert.equal(formatTime(3661), "1:01:01");
  assert.equal(formatTime(-1), "0:00");
});

test("chapter intervals end before an adjacent chapter starts", () => {
  assert.equal(includesTime({ t_start: 10, t_end: 20 }, 20), false);
  assert.equal(includesTime({ t_start: 10, t_end: 20 }, 20, true), true);
});

test("storage labels use the library's decimal separator", () => {
  assert.equal(formatBytes(1536), "1,5 KB");
});
