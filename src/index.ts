/**
 * Universal session compaction extension for Pi 1.10.0.
 *
 * Combines two complementary compaction triggers with same-vendor backend routing:
 * 1. Deterministic 200K-token ceiling auto-compaction so large-window models compact
 *    before context rot sets in.
 * 2. SelfCompact autonomous first-principles rubric probing (Li et al., arXiv:2606.23525),
 *    which runs a tool-free warm-prefix self-check after qualifying tool rounds and
 *    compacts early only when C1 (closed unit), C2 (summarizable), C3 (progress), and
 *    not-N1 (not stuck) all hold with verbatim evidence.
 * 3. Same-vendor backend execution:
 *    - OpenAI Responses (openai-responses / openai-codex-responses): native Remote V2
 *      encrypted compaction via compaction_trigger -> type:"compaction" encrypted blob.
 *    - Non-OpenAI providers (google-ai-ultra / Antigravity, DeepSeek, Anthropic, etc.)
 *      and proxies without compaction_trigger: warm-prefix natural-language self-summary
 *      with zero hard truncation on tool outputs or summaries.
 */
import {
  contentText,
  type Api,
  type AssistantMessage,
  type Message,
  type Model,
} from "@earendil-works/pi-ai";
import {
  buildSessionProjection,
  convertToLlm,
  DEFAULT_COMPACTION_SETTINGS,
  estimateTokens,
  findCutPoint,
  type CompactionSettings,
  type ExtensionAPI,
  type ExtensionContext,
  type SessionEntry,
} from "@earendil-works/pi-coding-agent";

export type RubricField = "C1" | "C2" | "C3" | "N1";

export interface RubricVerdict {
  fire: boolean;
  answers: Record<RubricField, "Y" | "N" | null>;
  reason: string;
}

export interface RemoteV2Details {
  kind: "openai-remote-v2";
  marker: string;
  model: string;
  id?: string;
  encryptedContent: string;
  trigger: string;
}

export interface SelfCompactOptions {
  thresholdTokens?: number;
  minProbeTokens?: number;
  minEvictableTokens?: number;
  minRound?: number;
  probePeriod?: number;
  selfCheckEnabled?: boolean;
}

export interface CompactionPlan {
  firstKeptEntryId: string | null;
  tokensBefore: number;
  evictedTokens: number;
  prefixMessages: Message[];
  previousV2?: RemoteV2Details;
}

interface CompactionOutcome {
  summary: string;
  firstKeptEntryId: string | null;
  tokensBefore: number;
  usage?: AssistantMessage["usage"];
  details: unknown;
}

const RUBRIC_FIELDS: readonly RubricField[] = ["C1", "C2", "C3", "N1"];
const WORD_SEPARATORS = " \t\r\n:.-—()[]\"'*,;|/";

const SELFCHECK_PROMPT = `You are deciding whether to compact earlier conversation history into a checkpoint while keeping recent turns verbatim.
Compaction is irreversible for evicted turns and is safe ONLY when ALL FOUR conditions hold:
(C1) CLOSED-UNIT: Latest step finished a coherent action or sub-analysis with its result visible, not mid-thought.
(C2) SUMMARIZABLE: Earlier state reduces to concrete verified facts and active constraints without losing dispersed hypotheses still needed verbatim.
(C3) PROGRESS: Meaningful new verified facts, state changes, or sub-goal progress occurred since start or last compaction.
(N1) STUCK: At least 3 of the last 4 tool rounds repeated the same failure or yielded no new progress (<4 rounds => N).
Every Y requires verbatim quoted evidence from the trajectory above; answers without evidence default to N.
Output exactly 4 lines with no preamble or trailing text:
C1: Y/N -- <quoted evidence>
C2: Y/N -- <verified facts with quotes if Y, or dispersed detail that would be lost if N>
C3: Y/N -- <new fact or state change>
N1: Y/N -- <evidence>`;

const SUMMARIZE_PROMPT = `Evaluate the conversation history above and write a faithful checkpoint summary that REPLACES it before the kept recent turns.
1. Preserve only explicitly verified facts, exact identifiers, file paths, parameter values, command outcomes, and active constraints.
2. When later user messages correct or override earlier instructions, keep the active superseded state and drop obsolete instructions.
3. Never fabricate, guess, or infer unstated facts; omit uncertain details.
4. Output the checkpoint text directly without surrounding XML wrapper tags.`;

function readEnvInt(name: string): number | undefined {
  const parsed = Number.parseInt(process.env[name] ?? "", 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : undefined;
}

export function stripThinkBlocks(input: string): string {
  let out = input;
  while (true) {
    const lower = out.toLowerCase();
    const start = lower.indexOf("<think>");
    if (start < 0) return out;
    const end = lower.indexOf("</think>", start + "<think>".length);
    if (end < 0) return out.slice(0, start);
    out = out.slice(0, start) + out.slice(end + "</think>".length);
  }
}

function firstDecisionToken(rest: string): "Y" | "N" | null {
  let token = "";
  for (const ch of rest + " ") {
    if (!WORD_SEPARATORS.includes(ch)) {
      token += ch;
      continue;
    }
    const upper = token.toUpperCase();
    if (upper === "Y" || upper === "YES") return "Y";
    if (upper === "N" || upper === "NO") return "N";
    token = "";
  }
  return null;
}

export function parseSelfCheckVerdict(raw: string): RubricVerdict {
  const cleaned = stripThinkBlocks(raw);
  const answers: Record<RubricField, "Y" | "N" | null> = {
    C1: null,
    C2: null,
    C3: null,
    N1: null,
  };
  for (const rawLine of cleaned.split("\n")) {
    let line = rawLine.trim();
    while (line.startsWith("-") || line.startsWith("*")) {
      line = line.slice(1).trim();
    }
    const upper = line.toUpperCase();
    for (const field of RUBRIC_FIELDS) {
      if (!upper.startsWith(field)) continue;
      const tail = line.slice(field.length).trimStart();
      if (!tail.startsWith(":") && !tail.startsWith(".") && !tail.startsWith(")")) continue;
      const decision = firstDecisionToken(tail.slice(1));
      if (decision) answers[field] = decision;
    }
  }
  if (RUBRIC_FIELDS.some((field) => answers[field] === null)) {
    return { fire: false, answers, reason: "incomplete" };
  }
  const fire =
    answers.C1 === "Y" &&
    answers.C2 === "Y" &&
    answers.C3 === "Y" &&
    answers.N1 === "N";
  return { fire, answers, reason: fire ? "first_principles_pass" : "rubric_hold" };
}

function findLatestRemoteV2(
  branch: readonly SessionEntry[],
  modelId?: string,
): RemoteV2Details | undefined {
  for (let i = branch.length - 1; i >= 0; i--) {
    if (branch[i].type !== "compaction") continue;
    const details = (branch[i] as { details?: Partial<RemoteV2Details> }).details;
    if (details?.kind !== "openai-remote-v2" || !details.marker || !details.encryptedContent) {
      return undefined;
    }
    if (modelId && details.model !== modelId) return undefined;
    return details as RemoteV2Details;
  }
  return undefined;
}

function itemHasMarker(item: unknown, marker: string): boolean {
  if (!item || typeof item !== "object") return false;
  const rec = item as { role?: unknown; content?: unknown };
  if (rec.role !== "user") return false;
  if (typeof rec.content === "string") return rec.content.includes(marker);
  if (!Array.isArray(rec.content)) return false;
  return rec.content.some((part) => typeof part?.text === "string" && part.text.includes(marker));
}

export function injectRemoteV2Blob(
  payload: unknown,
  v2: RemoteV2Details | undefined,
): Record<string, unknown> | undefined {
  if (!v2 || !payload || typeof payload !== "object") return undefined;
  const body = payload as Record<string, unknown>;
  if (body.model !== v2.model || !Array.isArray(body.input)) return undefined;
  const idx = body.input.findIndex((item) => itemHasMarker(item, v2.marker));
  if (idx < 0) return undefined;
  const nextInput = [...body.input];
  let dropCount = 1;
  while (
    (nextInput[idx + dropCount] as { type?: string } | undefined)?.type === "configuration_update"
  ) {
    dropCount += 1;
  }
  nextInput.splice(idx, dropCount, {
    type: "compaction",
    encrypted_content: v2.encryptedContent,
  });
  return { ...body, input: nextInput };
}

function isToolCallEntry(entry: SessionEntry): boolean {
  if (entry.type !== "message" || entry.message.role !== "assistant") return false;
  return (
    Array.isArray(entry.message.content) &&
    entry.message.content.some((block) => block.type === "toolCall")
  );
}

export function countToolRoundsSinceGate(branch: readonly SessionEntry[]): {
  roundsSinceCompaction: number;
  roundsSinceProbe: number;
  hasProbeSinceCompaction: boolean;
} {
  let roundsSinceCompaction = 0;
  let roundsSinceProbe = 0;
  let sawProbe = false;
  for (let i = branch.length - 1; i >= 0; i--) {
    const entry = branch[i];
    if (entry.type === "compaction") break;
    if (entry.type === "usage" && entry.kind === "selfcompact_probe") {
      sawProbe = true;
      continue;
    }
    if (isToolCallEntry(entry)) {
      roundsSinceCompaction += 1;
      if (!sawProbe) roundsSinceProbe += 1;
    }
  }
  return { roundsSinceCompaction, roundsSinceProbe, hasProbeSinceCompaction: sawProbe };
}

export function buildCompactionPlan(
  branchEntries: SessionEntry[],
  settings?: Partial<CompactionSettings>,
  forcedFirstKeptEntryId?: string,
  tokensBeforeOverride?: number,
  allowSelfRetaining = false,
): CompactionPlan | undefined {
  if (branchEntries.length === 0 || branchEntries[branchEntries.length - 1].type === "compaction") {
    return undefined;
  }
  const projection = buildSessionProjection(branchEntries);
  const entries = projection.entries;
  let prevIdx = -1;
  for (let i = entries.length - 1; i >= 0; i--) {
    if (entries[i].sourceEntry.type === "compaction" && entries[i].messages.length > 0) {
      prevIdx = i;
      break;
    }
  }
  const sliceStart = prevIdx >= 0 ? prevIdx : 0;
  const boundaryStart = prevIdx >= 0 ? prevIdx + 1 : 0;
  const keepRecent = settings?.keepRecentTokens ?? DEFAULT_COMPACTION_SETTINGS.keepRecentTokens;
  let keptIdx = forcedFirstKeptEntryId
    ? entries.findIndex((entry) => entry.sourceEntry.id === forcedFirstKeptEntryId)
    : findCutPoint(
        entries.map((entry) => entry.sourceEntry),
        boundaryStart,
        entries.length,
        keepRecent,
      ).firstKeptEntryIndex;

  if (
    keptIdx > boundaryStart &&
    keptIdx < entries.length &&
    !entries[keptIdx].messages.some((m) => m.role === "user" || m.role === "custom")
  ) {
    const nextUserIdx = entries.findIndex(
      (entry, i) =>
        i > keptIdx && entry.messages.some((m) => m.role === "user" || m.role === "custom"),
    );
    if (nextUserIdx > keptIdx) keptIdx = nextUserIdx;
  }

  const hasEvictedBefore = (endIdx: number): boolean =>
    endIdx > boundaryStart &&
    entries
      .slice(boundaryStart, endIdx)
      .some((entry) => entry.messages.some((message) => message.role !== "system"));

  let firstKeptEntryId: string | null = entries[keptIdx]?.sourceEntry.id ?? null;
  let prefixEndIdx = keptIdx;
  if (!firstKeptEntryId || !hasEvictedBefore(keptIdx)) {
    if (!allowSelfRetaining || !hasEvictedBefore(entries.length)) return undefined;
    firstKeptEntryId = null;
    prefixEndIdx = entries.length;
  }

  const tokensBefore =
    tokensBeforeOverride ??
    projection.messages.reduce((sum, message) => sum + estimateTokens(message), 0);
  const previousV2 =
    prevIdx >= 0 ? findLatestRemoteV2([entries[prevIdx].sourceEntry]) : undefined;
  const evictedTokens = convertToLlm(
    entries.slice(boundaryStart, prefixEndIdx).flatMap((entry) => entry.messages),
  ).reduce((sum, message) => sum + estimateTokens(message), 0);
  const prefixMessages = convertToLlm(
    entries.slice(sliceStart, prefixEndIdx).flatMap((entry) => entry.messages),
  );
  return { firstKeptEntryId, tokensBefore, evictedTokens, prefixMessages, previousV2 };
}

async function safeStream(
  ctx: ExtensionContext,
  model: Model<Api>,
  messages: Message[],
  options: Parameters<ExtensionContext["modelRegistry"]["streamSimple"]>[2],
): Promise<AssistantMessage | undefined> {
  try {
    return await ctx.modelRegistry.streamSimple(model, { messages }, options).result();
  } catch {
    return undefined;
  }
}

async function tryOpenAiRemoteV2(
  ctx: ExtensionContext,
  model: Model<Api>,
  plan: CompactionPlan,
  signal: AbortSignal | undefined,
  trigger: string,
): Promise<CompactionOutcome | undefined> {
  if (model.api !== "openai-responses" && model.api !== "openai-codex-responses") {
    return undefined;
  }
  let captured: { id?: string; encrypted_content: string } | undefined;
  const res = await safeStream(ctx, model, plan.prefixMessages, {
    reasoning: ctx.thinkingLevel && ctx.thinkingLevel !== "off" ? ctx.thinkingLevel : undefined,
    sessionId: ctx.sessionManager.getSessionId(),
    signal,
    transport: "sse",
    onPayload: (raw) => {
      const base = (injectRemoteV2Blob(raw, plan.previousV2) ?? raw) as Record<string, unknown>;
      if (!Array.isArray(base.input)) return undefined;
      const nextInput = [...base.input];
      while (
        nextInput.length > 0 &&
        (nextInput[nextInput.length - 1] as { type?: string })?.type === "configuration_update"
      ) {
        nextInput.pop();
      }
      nextInput.push({ type: "compaction_trigger" });
      const { max_output_tokens: _m, tool_choice: _tc, context_management: _cm, ...rest } = base;
      return { ...rest, stream: true, store: false, input: nextInput };
    },
    onProviderStreamEvent: (data) => {
      const ev = data as {
        type?: string;
        item?: { type?: string; id?: string; encrypted_content?: string };
        response?: { output?: Array<{ type?: string; id?: string; encrypted_content?: string }> };
      };
      if (
        ev?.type === "response.output_item.done" &&
        ev.item?.type === "compaction" &&
        ev.item.encrypted_content
      ) {
        captured = { id: ev.item.id, encrypted_content: ev.item.encrypted_content };
      } else if (ev?.type === "response.completed" && !captured) {
        const item = (ev.response?.output ?? []).find(
          (out) => out?.type === "compaction" && out.encrypted_content,
        );
        if (item?.encrypted_content) {
          captured = { id: item.id, encrypted_content: item.encrypted_content };
        }
      }
    },
  });
  if (!res || res.stopReason !== "stop" || !captured?.encrypted_content) {
    return undefined;
  }
  const marker = "[OpenAI Remote V2 encrypted compaction " + (captured.id ?? String(Date.now())) + "]";
  const details: RemoteV2Details = {
    kind: "openai-remote-v2",
    marker,
    model: model.id,
    id: captured.id,
    encryptedContent: captured.encrypted_content,
    trigger,
  };
  return {
    summary: marker,
    firstKeptEntryId: plan.firstKeptEntryId,
    tokensBefore: plan.tokensBefore,
    usage: res.usage,
    details,
  };
}

async function runCompaction(
  ctx: ExtensionContext,
  plan: CompactionPlan,
  customInstructions: string | undefined,
  signal: AbortSignal | undefined,
  trigger: string,
): Promise<CompactionOutcome | undefined> {
  const model = ctx.model;
  if (!model) return undefined;
  const v2Result = await tryOpenAiRemoteV2(ctx, model, plan, signal, trigger);
  if (v2Result || signal?.aborted) return v2Result;

  const promptText = customInstructions
    ? SUMMARIZE_PROMPT + "\n\nAdditional focus: " + customInstructions
    : SUMMARIZE_PROMPT;
  const promptMessage: Message = {
    role: "user",
    content: [{ type: "text", text: promptText }],
    timestamp: Date.now(),
  };
  const res = await safeStream(ctx, model, [...plan.prefixMessages, promptMessage], {
    toolChoice: "none",
    reasoning: "low",
    sessionId: ctx.sessionManager.getSessionId(),
    signal,
    onPayload: (raw) => injectRemoteV2Blob(raw, plan.previousV2),
  });
  if (!res || res.stopReason !== "stop") {
    return undefined;
  }
  const summary = stripThinkBlocks(contentText(res.content)).trim();
  if (!summary) return undefined;
  return {
    summary,
    firstKeptEntryId: plan.firstKeptEntryId,
    tokensBefore: plan.tokensBefore,
    usage: res.usage,
    details: { kind: "warm-prefix-summary", model: model.id, trigger },
  };
}

async function probeSelfCheck(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  model: Model<Api>,
  branch: readonly SessionEntry[],
  llmMessages: readonly Message[],
): Promise<boolean> {
  const latestV2 = findLatestRemoteV2(branch, model.id);
  const probeMessage: Message = {
    role: "user",
    content: [{ type: "text", text: SELFCHECK_PROMPT }],
    timestamp: Date.now(),
  };
  const probe = await safeStream(ctx, model, [...llmMessages, probeMessage], {
    toolChoice: "none",
    reasoning: "low",
    sessionId: ctx.sessionManager.getSessionId(),
    signal: ctx.signal,
    onPayload: (raw) => injectRemoteV2Blob(raw, latestV2),
  });
  if (probe?.usage) {
    pi.appendUsage({
      kind: "selfcompact_probe",
      provider: model.provider,
      model: model.id,
      usage: probe.usage,
    });
  }
  return probe?.stopReason === "stop" && parseSelfCheckVerdict(contentText(probe.content)).fire;
}

export function createSelfCompactExtension(options: SelfCompactOptions = {}) {
  const thresholdTokens =
    options.thresholdTokens ?? readEnvInt("PI_COMPACT_THRESHOLD_TOKENS") ?? 200_000;
  const minProbeTokens =
    options.minProbeTokens ??
    readEnvInt("PI_SELF_COMPACT_MIN_TOKENS") ??
    Math.floor(thresholdTokens * 0.75);
  const minEvictableTokens =
    options.minEvictableTokens ??
    readEnvInt("PI_SELF_COMPACT_MIN_EVICTABLE_TOKENS") ??
    Math.floor(thresholdTokens * 0.3);
  const minRound = options.minRound ?? 3;
  const probePeriod = options.probePeriod ?? 2;
  const selfCheckEnabled =
    options.selfCheckEnabled ?? process.env.PI_SELF_COMPACT_PROBE === "1";

  return function piSelfCompact(pi: ExtensionAPI): void {
    let lastFallbackProbeRound: number | undefined;
    pi.on("session_start", () => {
      lastFallbackProbeRound = undefined;
    });
    pi.on("session_compact", () => {
      lastFallbackProbeRound = undefined;
    });
    pi.on("before_provider_request", (event, ctx) => {
      const latestV2 = findLatestRemoteV2(ctx.sessionManager.getBranch(), ctx.model?.id);
      return injectRemoteV2Blob(event.payload, latestV2);
    });

    pi.on("session_before_compact", async (event, ctx) => {
      const prep = event.preparation;
      const plan = buildCompactionPlan(
        event.branchEntries,
        prep.settings,
        prep.firstKeptEntryId,
        prep.tokensBefore,
        false,
      );
      if (!plan || !plan.firstKeptEntryId) return undefined;
      const out = await runCompaction(ctx, plan, event.customInstructions, event.signal, event.reason);
      if (!out || !out.firstKeptEntryId) return undefined;
      return {
        compaction: {
          summary: out.summary,
          firstKeptEntryId: out.firstKeptEntryId,
          tokensBefore: out.tokensBefore,
          usage: out.usage,
          details: out.details,
        },
      };
    });

    pi.on("turn_end", async (event, ctx) => {
      const model = ctx.model;
      const settings = pi.getSettings().compaction;
      if (event.outcome !== "completed" || !model || settings?.enabled === false) {
        return undefined;
      }
      const branch = ctx.sessionManager.getBranch();
      const reported = ctx.getContextUsage()?.tokens;
      const estimated = event.context.contextMessages.reduce(
        (sum, msg) => sum + estimateTokens(msg),
        0,
      );
      const liveTokens =
        typeof reported === "number" && reported > 0 ? Math.max(reported, estimated) : estimated;
      const reserve = settings?.reserveTokens ?? DEFAULT_COMPACTION_SETTINGS.reserveTokens;
      const ceiling = Math.max(1, Math.min(thresholdTokens, model.contextWindow - reserve));

      let trigger: string | undefined;
      let plan: CompactionPlan | undefined;
      if (liveTokens >= ceiling) {
        const allowSelfRetaining = event.toolResults.length === 0;
        plan = buildCompactionPlan(branch, settings, undefined, liveTokens, allowSelfRetaining);
        trigger = "threshold-200k";
      } else if (selfCheckEnabled && event.toolResults.length > 0) {
        const gate = countToolRoundsSinceGate(branch);
        if (lastFallbackProbeRound !== undefined && gate.roundsSinceCompaction < lastFallbackProbeRound) {
          lastFallbackProbeRound = undefined;
        }
        const sinceFallback =
          lastFallbackProbeRound !== undefined
            ? gate.roundsSinceCompaction - lastFallbackProbeRound
            : undefined;
        const hasProbed = gate.hasProbeSinceCompaction || sinceFallback !== undefined;
        const roundsSinceLastProbe = gate.hasProbeSinceCompaction
          ? Math.min(gate.roundsSinceProbe, sinceFallback ?? gate.roundsSinceProbe)
          : (sinceFallback ?? gate.roundsSinceCompaction);
        const periodReady = !hasProbed || roundsSinceLastProbe >= probePeriod;
        if (
          gate.roundsSinceCompaction >= minRound &&
          liveTokens >= minProbeTokens &&
          periodReady
        ) {
          plan = buildCompactionPlan(branch, settings, undefined, liveTokens, false);
          if (plan && plan.evictedTokens >= minEvictableTokens) {
            lastFallbackProbeRound = gate.roundsSinceCompaction;
            if (await probeSelfCheck(pi, ctx, model, branch, event.context.llmMessages)) {
              trigger = "selfcompact";
            }
          }
        }
      }

      if (!trigger || !plan) return undefined;
      const result = await runCompaction(ctx, plan, undefined, ctx.signal, trigger);
      if (!result) return undefined;
      lastFallbackProbeRound = undefined;
      return {
        entries: [
          {
            type: "compaction",
            summary: result.summary,
            firstKeptEntryId: result.firstKeptEntryId,
            details: result.details,
            usage: result.usage,
          },
        ],
      };
    });
  };
}

export default createSelfCompactExtension();
