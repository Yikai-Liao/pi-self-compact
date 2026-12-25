import { describe, expect, it } from "vitest";
import { SessionManager, buildSessionProjection, convertToLlm } from "@earendil-works/pi-coding-agent";
import type { AssistantMessage, Model, Usage } from "@earendil-works/pi-ai";
import {
  buildCompactionPlan,
  createSelfCompactExtension,
  injectRemoteV2Blob,
  parseSelfCheckVerdict,
  stripThinkBlocks,
  type RemoteV2Details,
} from "../src/index.ts";

function makeUsage(totalTokens: number, cacheRead = 0): Usage {
  return {
    input: Math.max(0, totalTokens - cacheRead),
    output: 32,
    cacheRead,
    cacheWrite: 0,
    totalTokens,
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
  };
}

function makeAssistantText(model: Model<any>, text: string, totalTokens = 1000): AssistantMessage {
  return {
    role: "assistant",
    content: [{ type: "text", text }],
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: makeUsage(totalTokens),
    stopReason: "stop",
    timestamp: Date.now(),
  };
}

const OPENAI_MODEL: Model<"openai-responses"> = {
  id: "gpt-6.2-sol",
  name: "GPT 6.2 Sol",
  api: "openai-responses",
  provider: "openai",
  baseUrl: "https://api.openai.com/v1",
  reasoning: true,
  input: ["text", "image"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  contextWindow: 400_000,
  maxTokens: 64_000,
};

const ANTIGRAVITY_MODEL: Model<"google-interactions"> = {
  id: "gemini-4-carbon",
  name: "Gemini 4 Carbon",
  api: "google-interactions",
  provider: "google-ai-ultra",
  baseUrl: "https://generativelanguage.googleapis.com/v1beta",
  reasoning: true,
  input: ["text", "image"],
  cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
  contextWindow: 400_000,
  maxTokens: 65_536,
};

describe("parseSelfCheckVerdict (zero-regex first-principles rubric)", () => {
  it("fires only when C1=Y, C2=Y, C3=Y, and N1=N", () => {
    const pass = parseSelfCheckVerdict([
      "C1: Y -- \"completed verification\"",
      "C2: Y -- 1. port is 8080 \"LISTEN 8080\"",
      "C3: Y -- discovered active config path",
      "N1: N -- latest read returned new schema",
    ].join("\n"));
    expect(pass.fire).toBe(true);
    expect(pass.reason).toBe("first_principles_pass");
    expect(pass.answers).toEqual({ C1: "Y", C2: "Y", C3: "Y", N1: "N" });
  });

  it("strips <think> blocks so draft tokens inside thinking do not spoof answers", () => {
    const raw = [
      "<think>",
      "C1: Y -- maybe?",
      "C2: Y -- maybe?",
      "C3: Y -- maybe?",
      "N1: N -- maybe?",
      "</think>",
      "- C1: Yes -- \"done\"",
      "- C2: No -- active negative hypothesis elimination across 7 files",
      "- C3: Yes -- found 2 candidates",
      "- N1: No -- new file read",
    ].join("\n");
    const verdict = parseSelfCheckVerdict(raw);
    expect(verdict.fire).toBe(false);
    expect(verdict.answers.C2).toBe("N");
    expect(verdict.reason).toBe("rubric_hold");
  });

  it("rejects known violating cases: stuck (N1=Y), mid-thought (C1=N), no progress (C3=N), incomplete, and non-verdict words", () => {
    const stuck = parseSelfCheckVerdict("C1: Y -- ok\nC2: Y -- ok\nC3: Y -- ok\nN1: Y -- 3 failed retries");
    expect(stuck.fire).toBe(false);
    expect(stuck.reason).toBe("rubric_hold");

    const midThought = parseSelfCheckVerdict("C1: N -- mid-step\nC2: Y -- ok\nC3: Y -- ok\nN1: N -- ok");
    expect(midThought.fire).toBe(false);

    const noProgress = parseSelfCheckVerdict("C1: Y -- ok\nC2: Y -- ok\nC3: N -- identical\nN1: N -- ok");
    expect(noProgress.fire).toBe(false);

    const incomplete = parseSelfCheckVerdict("C1: Y -- ok\nC2: Y -- ok\nC3: Y -- ok");
    expect(incomplete.fire).toBe(false);
    expect(incomplete.reason).toBe("incomplete");

    const wordCollision = parseSelfCheckVerdict(
      "C1: YesterdayNote\nC2: Y -- ok\nC3: Y -- ok\nN1: N -- ok",
    );
    expect(wordCollision.fire).toBe(false);
    expect(wordCollision.answers.C1).toBeNull();

    expect(stripThinkBlocks("before<THINK>hidden")).toBe("before");
  });
});

describe("buildCompactionPlan & injectRemoteV2Blob (zero truncation & multi-cliff chaining)", () => {
  it("preserves 50,000-char tool outputs verbatim in prefixMessages and chains Remote V2 blobs cleanly", () => {
    const sm = SessionManager.inMemory("/workspace");
    sm.appendMessage({ role: "system", content: "System instructions", timestamp: 1 } as any);
    sm.appendMessage({ role: "user", content: [{ type: "text", text: "Inspect large dump" }], timestamp: 2 });
    sm.appendMessage({
      role: "assistant",
      content: [{ type: "toolCall", id: "call_1|fc_1", name: "read", arguments: { path: "big.log" } }],
      api: OPENAI_MODEL.api,
      provider: OPENAI_MODEL.provider,
      model: OPENAI_MODEL.id,
      usage: makeUsage(15_000),
      stopReason: "toolUse",
      timestamp: 3,
    });
    const hugeToolText = "LONG_EVIDENCE_HEADER_" + "X".repeat(50_000) + "_LONG_EVIDENCE_TAIL";
    sm.appendMessage({
      role: "toolResult",
      toolCallId: "call_1|fc_1",
      toolName: "read",
      content: [{ type: "text", text: hugeToolText }],
      isError: false,
      timestamp: 4,
    });
    const keptUserId = sm.appendMessage({
      role: "user",
      content: [{ type: "text", text: "Recent kept user message " + "K".repeat(800) }],
      timestamp: 5,
    });
    sm.appendMessage(makeAssistantText(OPENAI_MODEL, "Recent kept reply", 20_000));

    const plan1 = buildCompactionPlan(sm.getBranch(), { keepRecentTokens: 200 });
    expect(plan1).toBeDefined();
    expect(plan1!.firstKeptEntryId).toBe(keptUserId);
    const serializedPrefix = JSON.stringify(plan1!.prefixMessages);
    expect(serializedPrefix.includes(hugeToolText)).toBe(true);
    expect(serializedPrefix.includes("Recent kept user message")).toBe(false);

    const v2Details: RemoteV2Details = {
      kind: "openai-remote-v2",
      marker: "[OpenAI Remote V2 encrypted compaction cmp_cliff1]",
      model: OPENAI_MODEL.id,
      id: "cmp_cliff1",
      encryptedContent: "gAAAAAB_ENCRYPTED_BLOB_1",
      trigger: "selfcompact",
    };
    sm.appendCompaction(v2Details.marker, plan1!.firstKeptEntryId, plan1!.tokensBefore, v2Details, true);

    const fakePayload = {
      model: OPENAI_MODEL.id,
      input: [
        { role: "developer", content: "System instructions" },
        {
          role: "user",
          content: [{ type: "input_text", text: "<summary>\n" + v2Details.marker + "\n</summary>" }],
        },
        { role: "user", content: [{ type: "input_text", text: "Recent kept user message" }] },
      ],
    };
    const injected = injectRemoteV2Blob(fakePayload, v2Details);
    expect(injected).toBeDefined();
    expect((injected!.input as any[])[1]).toEqual({
      type: "compaction",
      encrypted_content: "gAAAAAB_ENCRYPTED_BLOB_1",
    });
    expect(injectRemoteV2Blob(injected, v2Details)).toBeUndefined();
    expect(injectRemoteV2Blob({ ...fakePayload, model: "other-model" }, v2Details)).toBeUndefined();

    const splitTurnPayload = {
      model: OPENAI_MODEL.id,
      input: [
        { role: "developer", content: "System instructions" },
        { role: "user", content: "<summary>" + v2Details.marker + "</summary>" },
        { type: "configuration_update", reasoning: { effort: "low" } },
        { type: "configuration_update", reasoning: { effort: "high" } },
        { type: "function_call", call_id: "c1", id: "fc_1", name: "read", arguments: "{}" },
      ],
    };
    const splitInjected = injectRemoteV2Blob(splitTurnPayload, v2Details);
    expect(splitInjected?.input).toEqual([
      { role: "developer", content: "System instructions" },
      { type: "compaction", encrypted_content: "gAAAAAB_ENCRYPTED_BLOB_1" },
      { type: "function_call", call_id: "c1", id: "fc_1", name: "read", arguments: "{}" },
    ]);

    const keptUser2Id = sm.appendMessage({
      role: "user",
      content: [{ type: "text", text: "Turn after cliff 1 " + "Z".repeat(800) }],
      timestamp: 7,
    });
    sm.appendMessage(makeAssistantText(OPENAI_MODEL, "Reply after cliff 1", 25_000));
    const plan2 = buildCompactionPlan(sm.getBranch(), { keepRecentTokens: 200 });
    expect(plan2).toBeDefined();
    expect(plan2!.firstKeptEntryId).toBe(keptUser2Id);
    expect(plan2!.previousV2?.encryptedContent).toBe("gAAAAAB_ENCRYPTED_BLOB_1");
    expect(JSON.stringify(plan2!.prefixMessages).includes(hugeToolText)).toBe(false);

    // Mid-turn assistant cut snaps forward to the next clean user turn boundary when one exists
    const danglingAssistantId = sm.appendMessage(makeAssistantText(OPENAI_MODEL, "Dangling reply", 26_000));
    const cleanNextUserId = sm.appendMessage({
      role: "user",
      content: [{ type: "text", text: "Clean user turn boundary" }],
      timestamp: 9,
    });
    sm.appendMessage(makeAssistantText(OPENAI_MODEL, "Final reply", 27_000));
    const snappedPlan = buildCompactionPlan(sm.getBranch(), { keepRecentTokens: 200 }, danglingAssistantId);
    expect(snappedPlan?.firstKeptEntryId).toBe(cleanNextUserId);
  });

  it("excludes pre-Cliff-1 evicted messages and tool outputs from Cliff-2 prefixMessages", () => {
    const sm = SessionManager.inMemory("/workspace");
    sm.appendMessage({ role: "system", content: "System instructions", timestamp: 1 } as any);
    sm.appendMessage({
      role: "user",
      content: [{ type: "text", text: "PRE_CLIFF1_USER_FACT_DO_NOT_LEAK " + "A".repeat(600) }],
      timestamp: 2,
    });
    sm.appendMessage(makeAssistantText(ANTIGRAVITY_MODEL, "PRE_CLIFF1_ASSISTANT_REPLY", 5_000));
    const cliff1KeptId = sm.appendMessage({
      role: "user",
      content: [{ type: "text", text: "KEPT_ACROSS_CLIFF1_NOW_EVICTED_AT_CLIFF2 " + "B".repeat(600) }],
      timestamp: 4,
    });
    sm.appendMessage(makeAssistantText(ANTIGRAVITY_MODEL, "POST_CLIFF1_WORK_DONE", 8_000));

    const plan1 = buildCompactionPlan(sm.getBranch(), { keepRecentTokens: 150 });
    expect(plan1?.firstKeptEntryId).toBe(cliff1KeptId);
    sm.appendCompaction("CLIFF1_SUMMARY_CHECKPOINT", cliff1KeptId, plan1!.tokensBefore, { kind: "warm-prefix-summary" }, true);

    const cliff2KeptId = sm.appendMessage({
      role: "user",
      content: [{ type: "text", text: "NEWEST_KEPT_AT_CLIFF2 " + "C".repeat(600) }],
      timestamp: 6,
    });
    sm.appendMessage(makeAssistantText(ANTIGRAVITY_MODEL, "FINAL_KEPT_REPLY", 12_000));

    const plan2 = buildCompactionPlan(sm.getBranch(), { keepRecentTokens: 150 });
    expect(plan2?.firstKeptEntryId).toBe(cliff2KeptId);
    const cliff2Serialized = JSON.stringify(plan2!.prefixMessages);
    expect(cliff2Serialized.includes("CLIFF1_SUMMARY_CHECKPOINT")).toBe(true);
    expect(cliff2Serialized.includes("KEPT_ACROSS_CLIFF1_NOW_EVICTED_AT_CLIFF2")).toBe(true);
    expect(cliff2Serialized.includes("PRE_CLIFF1_USER_FACT_DO_NOT_LEAK")).toBe(false);
    expect(cliff2Serialized.includes("PRE_CLIFF1_ASSISTANT_REPLY")).toBe(false);
    expect(cliff2Serialized.includes("NEWEST_KEPT_AT_CLIFF2")).toBe(false);
  });
});

describe("createSelfCompactExtension (triggers, backends, fallback & controlled disable)", () => {
  function buildHarness(model: Model<any>, options: Parameters<typeof createSelfCompactExtension>[0], streamHandler: (messages: any[], opts: any) => Promise<{ message: AssistantMessage; payload?: any }>) {
    const sm = SessionManager.inMemory("/workspace");
    sm.appendMessage({ role: "system", content: "System prompt", timestamp: 1 } as any);
    const handlers = new Map<string, Function>();
    const usageRecords: any[] = [];
    const ext = createSelfCompactExtension(options);
    const pi: any = {
      on(event: string, fn: Function) {
        handlers.set(event, fn);
        return () => {};
      },
      getSettings: () => ({ compaction: { enabled: true, keepRecentTokens: 100, reserveTokens: 16_384 } }),
      appendUsage: (rec: any) => {
        usageRecords.push(rec);
        sm.appendUsage(rec.kind, rec.provider, rec.model, rec.usage, rec.note);
      },
    };
    ext(pi);

    let liveTokens = 10_000;
    const ctx: any = {
      model,
      signal: undefined,
      sessionManager: sm,
      getContextUsage: () => ({ tokens: liveTokens, contextWindow: model.contextWindow, percent: 10 }),
      modelRegistry: {
        streamSimple(_m: any, context: { messages: any[] }, opts: any) {
          return {
            result: async () => {
              const out = await streamHandler(context.messages, opts);
              return out.message;
            },
          };
        },
      },
    };

    const addToolRound = (round: number, tokens: number) => {
      liveTokens = tokens;
      sm.appendMessage({
        role: "user",
        content: [{ type: "text", text: "Round " + round + " " + "U".repeat(500) }],
        timestamp: round * 10,
      });
      const assistantMsg: AssistantMessage = {
        role: "assistant",
        content: [{ type: "toolCall", id: "c" + round + "|fc_" + round, name: "bash", arguments: { cmd: "ls" } }],
        api: model.api,
        provider: model.provider,
        model: model.id,
        usage: makeUsage(tokens),
        stopReason: "toolUse",
        timestamp: round * 10 + 1,
      };
      sm.appendMessage(assistantMsg);
      const toolResult: any = {
        role: "toolResult",
        toolCallId: "c" + round + "|fc_" + round,
        toolName: "bash",
        content: [{ type: "text", text: "Result " + round + " " + "R".repeat(500) }],
        isError: false,
        timestamp: round * 10 + 2,
      };
      sm.appendMessage(toolResult);
      const proj = buildSessionProjection(sm.getBranch());
      return handlers.get("turn_end")!(
        {
          type: "turn_end",
          outcome: "completed",
          turnIndex: round,
          message: assistantMsg,
          toolResults: [toolResult],
          context: {
            contextEntries: proj.entries,
            contextMessages: proj.messages,
            llmMessages: convertToLlm(proj.messages),
            pendingMessages: [],
            canContinue: true,
          },
        },
        ctx,
      );
    };

    return { sm, handlers, ctx, usageRecords, addToolRound, setLiveTokens: (t: number) => { liveTokens = t; } };
  }

  it("runs SelfCompact probe after minRound/minProbeTokens/probePeriod and executes OpenAI Remote V2 compaction", async () => {
    const calls: string[] = [];
    let probeCount = 0;
    const h = buildHarness(
      OPENAI_MODEL,
      { thresholdTokens: 200_000, minProbeTokens: 70_000, minEvictableTokens: 500, minRound: 3, probePeriod: 2, selfCheckEnabled: true },
      async (messages, opts) => {
        if (opts?.toolChoice === "none") {
          probeCount += 1;
          calls.push("probe:" + opts.reasoning);
          const verdictText = probeCount === 1
            ? "C1: Y -- ok\nC2: Y -- ok\nC3: Y -- ok\nN1: Y -- stuck retry"
            : "C1: Y -- closed\nC2: Y -- concise\nC3: Y -- new fact\nN1: N -- progressing";
          return { message: makeAssistantText(OPENAI_MODEL, verdictText, 85_000) };
        }
        calls.push("remote-v2");
        const mutated = await opts.onPayload({
          model: OPENAI_MODEL.id,
          max_output_tokens: 4096,
          input: [
            { role: "developer", content: "System prompt" },
            { role: "user", content: [{ type: "input_text", text: "Round 1" }] },
            { type: "configuration_update", reasoning: { effort: "high" } },
          ],
        });
        expect(mutated.max_output_tokens).toBeUndefined();
        expect(mutated.input[mutated.input.length - 1]).toEqual({ type: "compaction_trigger" });
        expect(mutated.input.some((x: any) => x.type === "configuration_update")).toBe(false);
        opts.onProviderStreamEvent({
          type: "response.output_item.done",
          item: { type: "compaction", id: "cmp_unit_1", encrypted_content: "gAAAAAB_UNIT_1" },
        });
        return { message: makeAssistantText(OPENAI_MODEL, "", 85_000) };
      },
    );

    expect(await h.addToolRound(1, 80_000)).toBeUndefined();
    expect(await h.addToolRound(2, 85_000)).toBeUndefined();
    expect(calls).toEqual([]);

    // Round 3 passes minRound=3 & minProbeTokens=70_000, probe #1 returns N1=Y (hold) -> no compaction
    expect(await h.addToolRound(3, 90_000)).toBeUndefined();
    expect(calls).toEqual(["probe:low"]);

    // Round 4 skipped due to probePeriod=2
    expect(await h.addToolRound(4, 95_000)).toBeUndefined();
    expect(calls).toEqual(["probe:low"]);

    // Round 5 probes again, passes C1&C2&C3&!N1, executes OpenAI Remote V2
    const boundary = await h.addToolRound(5, 100_000);
    expect(calls).toEqual(["probe:low", "probe:low", "remote-v2"]);
    expect(h.usageRecords.length).toBe(2);
    expect(boundary?.entries?.[0]?.type).toBe("compaction");
    expect(boundary.entries[0].details.kind).toBe("openai-remote-v2");
    expect(boundary.entries[0].details.encryptedContent).toBe("gAAAAAB_UNIT_1");
    expect(boundary.entries[0].details.trigger).toBe("selfcompact");
  });

  it("supports controlled disable of SelfCompact probe while firing deterministic 200K ceiling compaction", async () => {
    const calls: string[] = [];
    const h = buildHarness(
      ANTIGRAVITY_MODEL,
      { thresholdTokens: 200_000, minProbeTokens: 70_000, selfCheckEnabled: false },
      async (messages, opts) => {
        calls.push("warm-summary:" + String(opts?.toolChoice));
        const joined = JSON.stringify(messages);
        expect(joined.includes("Round 1")).toBe(true);
        return { message: makeAssistantText(ANTIGRAVITY_MODEL, "Active state: port=9000, verified clean.", 205_000) };
      },
    );

    for (let r = 1; r <= 5; r++) {
      expect(await h.addToolRound(r, 120_000)).toBeUndefined();
    }
    expect(calls).toEqual([]);

    const ceilingResult = await h.addToolRound(6, 205_000);
    expect(calls).toEqual(["warm-summary:none"]);
    expect(ceilingResult?.entries?.[0]?.summary).toBe("Active state: port=9000, verified clean.");
    expect(ceilingResult.entries[0].details).toEqual({
      kind: "warm-prefix-summary",
      model: "gemini-4-carbon",
      trigger: "threshold-200k",
    });
  });

  it("falls back to warm-prefix summary if an OpenAI-Responses proxy lacks compaction_trigger", async () => {
    const steps: string[] = [];
    const h = buildHarness(
      OPENAI_MODEL,
      { thresholdTokens: 50_000, selfCheckEnabled: false },
      async (_messages, opts) => {
        if (opts?.transport === "sse") {
          steps.push("v2-attempt");
          return {
            message: {
              ...makeAssistantText(OPENAI_MODEL, "", 55_000),
              stopReason: "error",
              errorMessage: "compaction_trigger unsupported by upstream proxy",
            },
          };
        }
        steps.push("fallback-warm-summary");
        return { message: makeAssistantText(OPENAI_MODEL, "Fallback checkpoint summary", 55_000) };
      },
    );

    await h.addToolRound(1, 20_000);
    const res = await h.addToolRound(2, 55_000);
    expect(steps).toEqual(["v2-attempt", "fallback-warm-summary"]);
    expect(res?.entries?.[0]?.summary).toBe("Fallback checkpoint summary");
    expect(res.entries[0].details.kind).toBe("warm-prefix-summary");
  });

  it("reconstructs tool-round counts on a resumed session without resetting to zero", async () => {
    const sm = SessionManager.inMemory("/workspace");
    sm.appendMessage({ role: "system", content: "System prompt", timestamp: 1 } as any);
    for (let r = 1; r <= 2; r++) {
      sm.appendMessage({ role: "user", content: [{ type: "text", text: "Prior " + r + " " + "P".repeat(400) }], timestamp: r * 10 });
      sm.appendMessage({
        role: "assistant",
        content: [{ type: "toolCall", id: "p" + r + "|fc_" + r, name: "read", arguments: { path: "a" } }],
        api: ANTIGRAVITY_MODEL.api, provider: ANTIGRAVITY_MODEL.provider, model: ANTIGRAVITY_MODEL.id,
        usage: makeUsage(80_000), stopReason: "toolUse", timestamp: r * 10 + 1,
      });
      sm.appendMessage({
        role: "toolResult", toolCallId: "p" + r + "|fc_" + r, toolName: "read",
        content: [{ type: "text", text: "Out " + r + " " + "Q".repeat(400) }], isError: false, timestamp: r * 10 + 2,
      });
    }

    let probedOnResumeRound = false;
    const handlers = new Map<string, Function>();
    createSelfCompactExtension({ thresholdTokens: 200_000, minProbeTokens: 70_000, minEvictableTokens: 300, minRound: 3, probePeriod: 2, selfCheckEnabled: true })({
      on(ev: string, fn: Function) { handlers.set(ev, fn); return () => {}; },
      getSettings: () => ({ compaction: { enabled: true, keepRecentTokens: 100, reserveTokens: 16_384 } }),
      appendUsage: (rec: any) => sm.appendUsage(rec.kind, rec.provider, rec.model, rec.usage, rec.note),
    } as any);

    // Simulate attaching to an existing resumed session (2 prior rounds + 1 new round = 3 === minRound)
    handlers.get("session_start")?.({}, {});
    sm.appendMessage({ role: "user", content: [{ type: "text", text: "Resumed round 3 " + "R".repeat(400) }], timestamp: 30 });
    const a3: AssistantMessage = {
      role: "assistant",
      content: [{ type: "toolCall", id: "p3|fc_3", name: "read", arguments: { path: "b" } }],
      api: ANTIGRAVITY_MODEL.api, provider: ANTIGRAVITY_MODEL.provider, model: ANTIGRAVITY_MODEL.id,
      usage: makeUsage(90_000), stopReason: "toolUse", timestamp: 31,
    };
    sm.appendMessage(a3);
    const tr3: any = {
      role: "toolResult", toolCallId: "p3|fc_3", toolName: "read",
      content: [{ type: "text", text: "Out 3" }], isError: false, timestamp: 32,
    };
    sm.appendMessage(tr3);
    const proj = buildSessionProjection(sm.getBranch());

    const res = await handlers.get("turn_end")!(
      {
        type: "turn_end", outcome: "completed", turnIndex: 3, message: a3, toolResults: [tr3],
        context: { contextEntries: proj.entries, contextMessages: proj.messages, llmMessages: convertToLlm(proj.messages), pendingMessages: [], canContinue: true },
      },
      {
        model: ANTIGRAVITY_MODEL, signal: undefined, sessionManager: sm,
        getContextUsage: () => ({ tokens: 90_000, contextWindow: 400_000, percent: 22.5 }),
        modelRegistry: {
          streamSimple: (_m: any, _c: any, opts: any) => ({
            result: async () => {
              if (opts?.reasoning === "low" && !probedOnResumeRound) {
                probedOnResumeRound = true;
                return makeAssistantText(ANTIGRAVITY_MODEL, "C1: Y -- ok\nC2: Y -- ok\nC3: Y -- ok\nN1: N -- ok", 90_000);
              }
              return makeAssistantText(ANTIGRAVITY_MODEL, "Resumed session summary", 90_000);
            },
          }),
        },
      },
    );
    expect(probedOnResumeRound).toBe(true);
    expect(res?.entries?.[0]?.summary).toBe("Resumed session summary");
  });

  it("compacts via self-retaining firstKeptEntryId=null when a single huge completed turn hits the 200K ceiling", async () => {
    const sm = SessionManager.inMemory("/workspace");
    sm.appendMessage({ role: "system", content: "System prompt", timestamp: 1 } as any);
    sm.appendMessage({ role: "user", content: [{ type: "text", text: "Huge single turn " + "H".repeat(2_000) }], timestamp: 2 });
    const a1 = makeAssistantText(ANTIGRAVITY_MODEL, "Short reply", 205_000);
    sm.appendMessage(a1);

    const handlers = new Map<string, Function>();
    createSelfCompactExtension({ thresholdTokens: 200_000 })({
      on(ev: string, fn: Function) { handlers.set(ev, fn); return () => {}; },
      getSettings: () => ({ compaction: { enabled: true, keepRecentTokens: 20_000, reserveTokens: 16_384 } }),
      appendUsage: () => {},
    } as any);

    const proj = buildSessionProjection(sm.getBranch());
    const out = await handlers.get("turn_end")!(
      {
        type: "turn_end", outcome: "completed", turnIndex: 1, message: a1, toolResults: [],
        context: { contextEntries: proj.entries, contextMessages: proj.messages, llmMessages: convertToLlm(proj.messages), pendingMessages: [], canContinue: false },
      },
      {
        model: ANTIGRAVITY_MODEL, signal: undefined, sessionManager: sm,
        getContextUsage: () => ({ tokens: 205_000, contextWindow: 400_000, percent: 51.25 }),
        modelRegistry: {
          streamSimple: () => ({
            result: async () => makeAssistantText(ANTIGRAVITY_MODEL, "Self-retaining 200K checkpoint", 205_000),
          }),
        },
      },
    );
    expect(out?.entries?.[0]?.type).toBe("compaction");
    expect(out.entries[0].firstKeptEntryId).toBeNull();
    expect(out.entries[0].summary).toBe("Self-retaining 200K checkpoint");
  });

  it("defaults to pure 200K threshold compaction (SelfCompact probe off unless opted in) and enforces minEvictableTokens", async () => {
    const defaultCalls: string[] = [];
    const hDefault = buildHarness(
      OPENAI_MODEL,
      {},
      async (_messages, opts) => {
        if (opts?.toolChoice === "none") {
          defaultCalls.push("probe");
          return { message: makeAssistantText(OPENAI_MODEL, "C1: Y -- ok\nC2: Y -- ok\nC3: Y -- ok\nN1: N -- ok", 180_000) };
        }
        defaultCalls.push("remote-v2");
        opts.onProviderStreamEvent({
          type: "response.output_item.done",
          item: { type: "compaction", id: "cmp_200k", encrypted_content: "gAAAAAB_200K" },
        });
        return { message: makeAssistantText(OPENAI_MODEL, "", 202_000) };
      },
    );

    for (let r = 1; r <= 4; r++) {
      expect(await hDefault.addToolRound(r, 175_000)).toBeUndefined();
    }
    expect(defaultCalls).toEqual([]);

    const hit200k = await hDefault.addToolRound(5, 202_000);
    expect(defaultCalls).toEqual(["remote-v2"]);
    expect(hit200k?.entries?.[0]?.details?.trigger).toBe("threshold-200k");

    // Verify minEvictableTokens blocks futile SelfCompact probes when newly evictable delta is too small
    const deltaCalls: string[] = [];
    const hDelta = buildHarness(
      OPENAI_MODEL,
      { thresholdTokens: 200_000, minProbeTokens: 150_000, minEvictableTokens: 50_000, selfCheckEnabled: true },
      async () => {
        deltaCalls.push("probe");
        return { message: makeAssistantText(OPENAI_MODEL, "C1: Y -- ok\nC2: Y -- ok\nC3: Y -- ok\nN1: N -- ok", 160_000) };
      },
    );
    for (let r = 1; r <= 4; r++) {
      expect(await hDelta.addToolRound(r, 160_000)).toBeUndefined();
    }
    expect(deltaCalls).toEqual([]);
  });

  it("handles 3-cliff mixed-backend chaining (Remote V2 -> warm-prefix -> Remote V2) and exact 150K/60K default gates", async () => {
    const sm = SessionManager.inMemory("/workspace");
    sm.appendMessage({ role: "system", content: "System instructions", timestamp: 1 } as any);
    sm.appendMessage({ role: "user", content: [{ type: "text", text: "Cliff 1 evicted " + "A".repeat(1200) }], timestamp: 2 });
    const k1 = sm.appendMessage({ role: "user", content: [{ type: "text", text: "Kept 1 " + "B".repeat(1200) }], timestamp: 3 });
    const p1 = buildCompactionPlan(sm.getBranch(), { keepRecentTokens: 200 })!;
    const v2_1: RemoteV2Details = {
      kind: "openai-remote-v2",
      marker: "[OpenAI Remote V2 encrypted compaction cmp_1]",
      model: OPENAI_MODEL.id,
      id: "cmp_1",
      encryptedContent: "BLOB_1",
      trigger: "threshold-200k",
    };
    sm.appendCompaction(v2_1.marker, k1, p1.tokensBefore, v2_1, true);

    // Cliff 2 falls back to warm-prefix summary -> previousV2 at Cliff 3 MUST be undefined (not stale BLOB_1!)
    const k2 = sm.appendMessage({ role: "user", content: [{ type: "text", text: "Kept 2 " + "C".repeat(1200) }], timestamp: 4 });
    const p2 = buildCompactionPlan(sm.getBranch(), { keepRecentTokens: 200 })!;
    expect(p2.previousV2?.encryptedContent).toBe("BLOB_1");
    sm.appendCompaction("WARM_SUMMARY_AT_CLIFF_2", k2, p2.tokensBefore, { kind: "warm-prefix-summary", model: OPENAI_MODEL.id, trigger: "threshold-200k" }, true);

    const k3 = sm.appendMessage({ role: "user", content: [{ type: "text", text: "Kept 3 " + "D".repeat(1200) }], timestamp: 5 });
    const p3 = buildCompactionPlan(sm.getBranch(), { keepRecentTokens: 200 })!;
    expect(p3.previousV2).toBeUndefined();
    expect(JSON.stringify(p3.prefixMessages).includes("WARM_SUMMARY_AT_CLIFF_2")).toBe(true);
    expect(JSON.stringify(p3.prefixMessages).includes("cmp_1")).toBe(false);

    // Cliff 3 returns to Remote V2 -> Cliff 4 chains BLOB_3 cleanly and evictedTokens counts only boundaryStart..prefixEndIdx
    const v2_3: RemoteV2Details = {
      kind: "openai-remote-v2",
      marker: "[OpenAI Remote V2 encrypted compaction cmp_3]",
      model: OPENAI_MODEL.id,
      id: "cmp_3",
      encryptedContent: "BLOB_3",
      trigger: "threshold-200k",
    };
    sm.appendCompaction(v2_3.marker, k3, p3.tokensBefore, v2_3, true);
    sm.appendMessage({ role: "user", content: [{ type: "text", text: "Final kept " + "E".repeat(1200) }], timestamp: 6 });
    const p4 = buildCompactionPlan(sm.getBranch(), { keepRecentTokens: 200 })!;
    expect(p4.previousV2?.encryptedContent).toBe("BLOB_3");
    expect(p4.evictedTokens).toBeGreaterThan(250);
    expect(p4.evictedTokens).toBeLessThan(600);

    // Verify exact default SelfCompact thresholds when opted in (minProbeTokens = 150,000; minEvictableTokens = 60,000)
    const probeEvents: number[] = [];
    const hOptIn = buildHarness(
      OPENAI_MODEL,
      { selfCheckEnabled: true },
      async () => {
        probeEvents.push(1);
        return { message: makeAssistantText(OPENAI_MODEL, "C1: N -- hold\nC2: Y -- ok\nC3: Y -- ok\nN1: N -- ok", 160_000) };
      },
    );
    // 3 small rounds at 160K reported liveTokens: liveTokens >= 150K passes, but evictedTokens < 60K blocks probing!
    await hOptIn.addToolRound(1, 160_000);
    await hOptIn.addToolRound(2, 160_000);
    await hOptIn.addToolRound(3, 160_000);
    expect(probeEvents.length).toBe(0);

    // Add >60,000 newly evictable tokens (~250,000 chars) + kept tail, first below 150K (149,999 -> blocked), then at 150,000 -> probes!
    hOptIn.sm.appendMessage({
      role: "user",
      content: [{ type: "text", text: "HUGE_EVICTABLE_" + "X".repeat(250_000) }],
      timestamp: 100,
    });
    await hOptIn.addToolRound(4, 149_999);
    expect(probeEvents.length).toBe(0);
    await hOptIn.addToolRound(5, 150_000);
    expect(probeEvents.length).toBe(1);
  });
});
