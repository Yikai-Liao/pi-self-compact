/**
 * Deterministic threshold session compaction extension for Pi 1.10.0.
 *
 * 1. Configurable threshold & kept-suffix budgets via options, environment variables,
 *    settings.json ("pi-self-compact" and "compaction"), and per-model overrides
 *    (defaults: 200,000 threshold tokens and 20,000 kept recent tokens).
 * 2. OpenAI Responses (openai-responses / openai-codex-responses): full-window Remote V2
 *    encrypted compaction (0..T -> type:"compaction") paired with the verbatim recent
 *    suffix dynamically bracketed in <suffix_in_previous_context>...</suffix_in_previous_context>
 *    at request projection time (zero session-tree custom_message or context_edit pollution).
 *    Manual /compact <customInstructions>, non-OpenAI providers, and proxies without
 *    compaction_trigger use warm-prefix checkpoint summarization on the evicted prefix [0..cut).
 * 3. Closed-set 4-label skill state ledger: queries Pi's live skill registry (pi.getCommands()),
 *    mechanically detects touched skills unified with prior compaction skill state, runs a
 *    warm-cache 4-label classification (ACTIVE | ON_DEMAND | COMPLETED | IRRELEVANT) when
 *    non-empty, and preserves ON_DEMAND / tracked skills across multi-round compactions
 *    without snapshotting SKILL.md bodies or conflicting with Pi's /reload mechanism.
 */
import { realpathSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
  contentText,
  type Api,
  type AssistantMessage,
  type Message,
  type Model,
  type Usage,
} from "@earendil-works/pi-ai";
import {
  buildSessionProjection,
  convertToLlm,
  DEFAULT_COMPACTION_SETTINGS,
  estimateTokens,
  findCutPoint,
  type ExtensionAPI,
  type ExtensionContext,
  type ProjectedSessionEntry,
  type SessionEntry,
  type SlashCommandInfo,
} from "@earendil-works/pi-coding-agent";

export const DEFAULT_THRESHOLD_TOKENS = 200_000;
export const SUFFIX_OPEN_TAG = "<suffix_in_previous_context>";
export const SUFFIX_CLOSE_TAG = "</suffix_in_previous_context>";

export type SkillStatus = "ACTIVE" | "ON_DEMAND" | "COMPLETED" | "IRRELEVANT";

export interface SkillLedgerItem {
  name: string;
  status: SkillStatus;
  note: string;
}

export interface ModelIdentity {
  provider?: string;
  api?: string;
  id: string;
}

export interface RemoteV2Details {
  kind: "openai-remote-v2";
  marker: string;
  provider: string;
  api: string;
  model: string;
  id?: string;
  encryptedContent: string;
  trigger: string;
  hasTaggedSuffix: boolean;
  skillLedger?: string;
  skills?: SkillLedgerItem[];
}

export interface WarmPrefixSummaryDetails {
  kind: "warm-prefix-summary";
  provider: string;
  api: string;
  model: string;
  trigger: string;
  skills?: SkillLedgerItem[];
}

export type SelfCompactDetails = RemoteV2Details | WarmPrefixSummaryDetails;

export interface SelfCompactOptions {
  thresholdTokens?: number;
  keepRecentTokens?: number;
}

export interface CompactionPlan {
  firstKeptEntryId: string | null;
  hasKeptSuffix: boolean;
  tokensBefore: number;
  fullMessages: Message[];
  evictedPrefixMessages: Message[];
  windowEntries: ProjectedSessionEntry[];
  previousV2?: RemoteV2Details;
  previousSkills: SkillLedgerItem[];
}

interface CompactionOutcome {
  summary: string;
  firstKeptEntryId: string | null;
  tokensBefore: number;
  usage?: Usage;
  details: SelfCompactDetails;
}

interface SkillNeedle {
  text: string;
  requireLeadingPathBoundary: boolean;
  requireTrailingPathBoundary: boolean;
}

const VALID_SKILL_STATUSES = new Set<SkillStatus>(["ACTIVE", "ON_DEMAND", "COMPLETED", "IRRELEVANT"]);

const SUMMARIZE_PROMPT = `Evaluate the conversation history above and write a faithful checkpoint summary that REPLACES it before the kept recent turns.
1. Preserve only explicitly verified facts, exact identifiers, file paths, parameter values, command outcomes, and active constraints.
2. When later user messages correct or override earlier instructions, keep the active superseded state and drop obsolete instructions.
3. Never fabricate, guess, or infer unstated facts; omit uncertain details.
4. Output the checkpoint text directly without surrounding XML wrapper tags.`;

const SKILL_TRIAGE_HEADER = `Classify ONLY the listed skills based on the conversation above.
Assign each listed skill to one of these four statuses:
- ACTIVE: governs active work and remains needed next turn (state current purpose or sub-goal)
- ON_DEMAND: not needed right now, but needed at a specific later phase (state the exact future phase or trigger to read it)
- COMPLETED: already used and finished for this task (state brief outcome)
- IRRELEVANT: inspected earlier and unrelated to this task; skip re-reading (state brief reason)
Output strictly one line per listed skill with no preamble or extra text:
<skill-name>: <ACTIVE|ON_DEMAND|COMPLETED|IRRELEVANT> -- <concise note>`;

function parseIntBound(val: unknown, min: number): number | undefined {
  if (typeof val === "number") {
    return Number.isSafeInteger(val) && val >= min ? val : undefined;
  }
  if (typeof val === "string") {
    const trimmed = val.trim();
    if (!/^\d+$/.test(trimmed)) return undefined;
    const parsed = Number(trimmed);
    return Number.isSafeInteger(parsed) && parsed >= min ? parsed : undefined;
  }
  return undefined;
}

export function resolveCompactionBudgets(
  options: SelfCompactOptions,
  rawSettings: unknown,
  model?: Pick<Model<Api>, "provider" | "id">,
): { thresholdTokens: number; keepRecentTokens: number } {
  const root = (rawSettings && typeof rawSettings === "object" ? rawSettings : {}) as Record<string, any>;
  const ext = root["pi-self-compact"];
  const comp = root.compaction;
  const key = model ? `${model.provider}/${model.id}` : undefined;
  const extOverride = key ? ext?.modelOverrides?.[key] : undefined;
  const compOverride = key ? comp?.modelOverrides?.[key] : undefined;

  const thresholdTokens =
    parseIntBound(options.thresholdTokens, 1) ??
    parseIntBound(process.env.PI_COMPACT_THRESHOLD_TOKENS, 1) ??
    parseIntBound(extOverride?.thresholdTokens, 1) ??
    parseIntBound(ext?.thresholdTokens, 1) ??
    parseIntBound(compOverride?.thresholdTokens, 1) ??
    parseIntBound(comp?.thresholdTokens, 1) ??
    DEFAULT_THRESHOLD_TOKENS;

  const keepRecentTokens =
    parseIntBound(options.keepRecentTokens, 0) ??
    parseIntBound(process.env.PI_COMPACT_KEEP_RECENT_TOKENS, 0) ??
    parseIntBound(extOverride?.keepRecentTokens, 0) ??
    parseIntBound(ext?.keepRecentTokens, 0) ??
    parseIntBound(compOverride?.keepRecentTokens, 0) ??
    parseIntBound(comp?.keepRecentTokens, 0) ??
    DEFAULT_COMPACTION_SETTINGS.keepRecentTokens;

  return { thresholdTokens, keepRecentTokens };
}

export function stripThinkBlocks(input: string): string {
  let out = input;
  while (true) {
    const lower = out.toLowerCase();
    const start = lower.indexOf("<think>");
    if (start < 0) return out;
    const end = lower.indexOf("</think>", start + 7);
    if (end < 0) return out.slice(0, start);
    out = out.slice(0, start) + out.slice(end + 8);
  }
}

function isOpenAiResponsesApi(api: string | undefined): boolean {
  return api === "openai-responses" || api === "openai-codex-responses";
}

function matchesRemoteV2Model(details: Partial<RemoteV2Details>, target?: ModelIdentity | string): boolean {
  if (!target) return false;
  const norm: ModelIdentity = typeof target === "string" ? { id: target } : target;
  if (details.model !== norm.id) return false;
  if (norm.api !== undefined) {
    if (!isOpenAiResponsesApi(norm.api) || details.api !== norm.api) return false;
  } else if (details.api !== undefined && !isOpenAiResponsesApi(details.api)) {
    return false;
  }
  if (norm.provider !== undefined && details.provider !== norm.provider) {
    return false;
  }
  return true;
}

function extractStoredSkills(entry: SessionEntry | undefined): SkillLedgerItem[] {
  if (entry?.type !== "compaction") return [];
  const raw = (entry as { details?: { skills?: unknown } }).details?.skills;
  if (!Array.isArray(raw)) return [];
  return raw.filter(
    (x): x is SkillLedgerItem =>
      Boolean(x) &&
      typeof x.name === "string" &&
      VALID_SKILL_STATUSES.has(x.status) &&
      typeof x.note === "string",
  );
}

function findLatestCompactionIndex(branch: readonly SessionEntry[]): number {
  for (let i = branch.length - 1; i >= 0; i--) {
    if (branch[i].type === "compaction") return i;
  }
  return -1;
}

export function findLatestRemoteV2(
  branch: readonly SessionEntry[],
  targetModel?: ModelIdentity | string,
): RemoteV2Details | undefined {
  const idx = findLatestCompactionIndex(branch);
  if (idx < 0) return undefined;
  const details = (branch[idx] as { details?: Partial<RemoteV2Details> }).details;
  if (details?.kind !== "openai-remote-v2" || !details.marker || !details.encryptedContent) {
    return undefined;
  }
  return matchesRemoteV2Model(details, targetModel) ? (details as RemoteV2Details) : undefined;
}

function makeTagUserMessage(tag: string): Message {
  return {
    role: "user",
    content: [{ type: "text", text: tag }],
    timestamp: 0,
  };
}

function messageHasExactText(msg: unknown, expected: string): boolean {
  if (!msg || typeof msg !== "object") return false;
  const rec = msg as { role?: unknown; content?: unknown };
  if (rec.role !== "user") return false;
  if (typeof rec.content === "string") return rec.content === expected;
  return (
    Array.isArray(rec.content) &&
    rec.content.length === 1 &&
    typeof rec.content[0]?.text === "string" &&
    rec.content[0].text === expected
  );
}

function itemHasMarker(item: unknown, marker: string): boolean {
  if (!item || typeof item !== "object") return false;
  const rec = item as { role?: unknown; content?: unknown };
  if (rec.role !== "user") return false;
  if (typeof rec.content === "string") return rec.content.includes(marker);
  return Array.isArray(rec.content) && rec.content.some((p) => typeof p?.text === "string" && p.text.includes(marker));
}

export function bracketContextSuffixMessages(
  messages: readonly AgentMessage[],
  branch: SessionEntry[],
  targetModel?: ModelIdentity | string,
): AgentMessage[] | undefined {
  const compIdx = findLatestCompactionIndex(branch);
  if (compIdx < 0) return undefined;
  const v2 = findLatestRemoteV2(branch, targetModel);
  if (!v2 || !v2.hasTaggedSuffix) return undefined;

  const preIds = new Set<string>();
  for (let i = 0; i < compIdx; i++) preIds.add(branch[i].id);
  const projection = buildSessionProjection(branch);
  let keptMessageCount = 0;
  for (let i = 1; i < projection.entries.length; i++) {
    const entry = projection.entries[i];
    if (!preIds.has(entry.sourceEntry.id)) continue;
    for (const msg of entry.messages) {
      if (msg.role !== "system") keptMessageCount += 1;
    }
  }
  if (keptMessageCount <= 0) return undefined;

  const markerIdx = messages.findIndex(
    (m) =>
      m.role === "compactionSummary" &&
      typeof (m as { summary?: unknown }).summary === "string" &&
      (m as { summary: string }).summary.includes(v2.marker),
  );
  if (markerIdx < 0 || markerIdx + 1 + keptMessageCount > messages.length) return undefined;
  if (messageHasExactText(messages[markerIdx + 1], SUFFIX_OPEN_TAG)) return undefined;

  const next = [...messages];
  next.splice(markerIdx + 1 + keptMessageCount, 0, makeTagUserMessage(SUFFIX_CLOSE_TAG));
  next.splice(markerIdx + 1, 0, makeTagUserMessage(SUFFIX_OPEN_TAG));
  return next;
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
  while ((nextInput[idx + dropCount] as { type?: string } | undefined)?.type === "configuration_update") {
    dropCount += 1;
  }
  const alreadyHasOpenTag = messageHasExactText(nextInput[idx + dropCount], SUFFIX_OPEN_TAG);
  const replacement: Record<string, unknown>[] = [{ type: "compaction", encrypted_content: v2.encryptedContent }];
  if (v2.skillLedger) {
    replacement.push({ role: "user", content: [{ type: "input_text", text: v2.skillLedger }] });
  }
  if (v2.hasTaggedSuffix && !alreadyHasOpenTag) {
    replacement.push({ role: "user", content: [{ type: "input_text", text: SUFFIX_OPEN_TAG }] });
  }
  nextInput.splice(idx, dropCount, ...replacement);
  return { ...body, input: nextInput };
}

function isTrailingPathChar(ch: string | undefined): boolean {
  return ch !== undefined && /[A-Za-z0-9._-]/.test(ch);
}

function hasValidLeadingPathBoundary(haystack: string, idx: number): boolean {
  if (idx === 0) return true;
  if (idx >= 7 && haystack.slice(idx - 7, idx) === "file://") return true;
  return !/[A-Za-z0-9._~/-]/.test(haystack[idx - 1]!);
}

function stringMatchesNeedle(haystack: string, needle: SkillNeedle): boolean {
  let pos = 0;
  while (true) {
    const idx = haystack.indexOf(needle.text, pos);
    if (idx < 0) return false;
    const leadingOk = !needle.requireLeadingPathBoundary || hasValidLeadingPathBoundary(haystack, idx);
    const trailingOk = !needle.requireTrailingPathBoundary || !isTrailingPathChar(haystack[idx + needle.text.length]);
    if (leadingOk && trailingOk) {
      return true;
    }
    pos = idx + 1;
  }
}

function buildSkillNeedles(commands: readonly SlashCommandInfo[]): Array<{ name: string; needles: SkillNeedle[] }> {
  const home = homedir();
  const addPath = (map: Map<string, SkillNeedle>, p: string | undefined, isDir: boolean) => {
    if (!p || p.startsWith("<") || p.startsWith("builtin:")) return;
    const full = isDir && !p.endsWith("/") ? p + "/" : p;
    const requireTrailingPathBoundary = !isDir;
    map.set(full, { text: full, requireLeadingPathBoundary: true, requireTrailingPathBoundary });
    if (home && full.startsWith(home + "/")) {
      const tilde = "~" + full.slice(home.length);
      map.set(tilde, { text: tilde, requireLeadingPathBoundary: true, requireTrailingPathBoundary });
    }
  };

  const out: Array<{ name: string; needles: SkillNeedle[] }> = [];
  for (const cmd of commands) {
    if (cmd.source !== "skill") continue;
    const name = cmd.name.startsWith("skill:") ? cmd.name.slice(6) : cmd.name;
    if (!name) continue;
    const needles = new Map<string, SkillNeedle>([
      [`<skill name="${name}"`, { text: `<skill name="${name}"`, requireLeadingPathBoundary: false, requireTrailingPathBoundary: false }],
      [`.skill("${name}"`, { text: `.skill("${name}"`, requireLeadingPathBoundary: false, requireTrailingPathBoundary: false }],
      [`.skill('${name}'`, { text: `.skill('${name}'`, requireLeadingPathBoundary: false, requireTrailingPathBoundary: false }],
    ]);
    const filePath = cmd.sourceInfo?.path;
    addPath(needles, filePath, false);
    const hasDedicatedSkillDir = Boolean(filePath && basename(filePath).toLowerCase() === "skill.md");
    if (hasDedicatedSkillDir && filePath) {
      addPath(needles, cmd.sourceInfo?.baseDir ?? dirname(filePath), true);
    }
    if (filePath) {
      try {
        const real = realpathSync(filePath);
        addPath(needles, real, false);
        if (basename(real).toLowerCase() === "skill.md") {
          addPath(needles, dirname(real), true);
        }
      } catch {}
    }
    out.push({ name, needles: [...needles.values()] });
  }
  return out;
}

function collectMessageStrings(val: unknown, out: string[]): void {
  if (typeof val === "string") {
    if (val.length > 0) out.push(val);
    return;
  }
  if (Array.isArray(val)) {
    for (const item of val) collectMessageStrings(item, out);
    return;
  }
  if (val && typeof val === "object") {
    for (const [k, v] of Object.entries(val)) {
      if (k === "thinkingSignature" || k === "textSignature" || k === "data" || k === "usage") continue;
      collectMessageStrings(v, out);
    }
  }
}

export function collectCandidateSkills(
  windowEntries: readonly ProjectedSessionEntry[],
  previousSkills: readonly SkillLedgerItem[],
  commands: readonly SlashCommandInfo[],
): string[] {
  const live = buildSkillNeedles(commands);
  if (live.length === 0) return [];
  const liveNames = new Set(live.map((s) => s.name));
  const ordered: string[] = [];
  const seen = new Set<string>();

  for (const prev of previousSkills) {
    if (liveNames.has(prev.name) && !seen.has(prev.name)) {
      seen.add(prev.name);
      ordered.push(prev.name);
    }
  }

  const strings: string[] = [];
  for (const entry of windowEntries) {
    if (entry.sourceEntry.type === "compaction") continue;
    for (const msg of entry.messages) {
      if (msg.role === "system") continue;
      collectMessageStrings((msg as { content?: unknown }).content, strings);
      collectMessageStrings((msg as { nestedCalls?: unknown }).nestedCalls, strings);
    }
  }
  if (strings.length === 0) return ordered;

  for (const skill of live) {
    if (!seen.has(skill.name) && strings.some((s) => skill.needles.some((n) => stringMatchesNeedle(s, n)))) {
      seen.add(skill.name);
      ordered.push(skill.name);
    }
  }
  return ordered;
}

export function parseSkillTriage(
  raw: string,
  candidates: readonly string[],
  previousSkills: readonly SkillLedgerItem[],
): SkillLedgerItem[] {
  const canonicalByLower = new Map(candidates.map((name) => [name.toLowerCase(), name]));
  const prevByName = new Map(previousSkills.map((item) => [item.name, item]));
  const parsed = new Map<string, SkillLedgerItem>();

  for (const rawLine of stripThinkBlocks(raw).split("\n")) {
    let line = rawLine.trim();
    while (line.startsWith("-") || line.startsWith("*")) line = line.slice(1).trim();
    const colonIdx = line.indexOf(":");
    if (colonIdx <= 0) continue;
    const rawName = line.slice(0, colonIdx).trim().replace(/^`|`$/g, "");
    const canonicalName = canonicalByLower.get(rawName.toLowerCase());
    if (!canonicalName) continue;

    const rest = line.slice(colonIdx + 1).trim();
    let statusToken = "";
    let afterIdx = rest.length;
    for (let i = 0; i < rest.length; i++) {
      const ch = rest[i];
      if (ch === " " || ch === "\t" || ch === ":" || ch === "—" || (ch === "-" && rest[i + 1] === "-")) {
        afterIdx = i;
        break;
      }
      statusToken += ch;
    }
    const normalized = statusToken.toUpperCase().replaceAll("-", "_") as SkillStatus;
    if (!VALID_SKILL_STATUSES.has(normalized)) continue;

    let note = rest.slice(afterIdx).trim();
    while (note.startsWith("-") || note.startsWith("—") || note.startsWith(":")) note = note.slice(1).trim();
    parsed.set(canonicalName, {
      name: canonicalName,
      status: normalized,
      note: note || prevByName.get(canonicalName)?.note || normalized.toLowerCase(),
    });
  }

  return candidates.map(
    (name) => parsed.get(name) ?? prevByName.get(name) ?? { name, status: "ON_DEMAND", note: "touched before compaction" },
  );
}

export function formatSkillLedger(skills: readonly SkillLedgerItem[]): string {
  if (skills.length === 0) return "";
  return ["<skill_ledger>", ...skills.map((s) => `- ${s.name}: ${s.status} -- ${s.note}`), "</skill_ledger>"].join("\n");
}

function projectSliceWithPreviousSuffixTags(
  slice: readonly ProjectedSessionEntry[],
  includeTags: boolean,
  prevPreIds: ReadonlySet<string>,
): Message[] {
  if (!includeTags || slice.length === 0) {
    return convertToLlm(slice.flatMap((e) => e.messages));
  }
  const headMsgs = convertToLlm(slice[0].messages);
  const keptMsgs = convertToLlm(
    slice
      .slice(1)
      .filter((e) => prevPreIds.has(e.sourceEntry.id))
      .flatMap((e) => e.messages),
  );
  const postMsgs = convertToLlm(
    slice
      .slice(1)
      .filter((e) => !prevPreIds.has(e.sourceEntry.id))
      .flatMap((e) => e.messages),
  );
  if (keptMsgs.length === 0) {
    return [...headMsgs, ...postMsgs];
  }
  return [...headMsgs, makeTagUserMessage(SUFFIX_OPEN_TAG), ...keptMsgs, makeTagUserMessage(SUFFIX_CLOSE_TAG), ...postMsgs];
}

export function buildCompactionPlan(
  branchEntries: SessionEntry[],
  keepRecentTokens: number,
  tokensBeforeOverride?: number,
  targetModel?: ModelIdentity | string,
): CompactionPlan | undefined {
  if (branchEntries.length === 0) return undefined;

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
  const isVisible = (e: ProjectedSessionEntry) => e.messages.some((m) => m.role !== "system");

  let firstKeptEntryId: string | null;
  let keptIdx: number;
  if (keepRecentTokens === 0) {
    if (!entries.slice(boundaryStart, entries.length).some(isVisible)) return undefined;
    firstKeptEntryId = null;
    keptIdx = entries.length;
  } else {
    const cutSource = entries.map((e): SessionEntry =>
      e.sourceEntry.type !== "compaction" && e.messages.length === 0
        ? ({ ...e.sourceEntry, type: "context_edit", targetId: e.sourceEntry.id, replacement: null } as SessionEntry)
        : e.sourceEntry,
    );
    keptIdx = findCutPoint(cutSource, boundaryStart, entries.length, keepRecentTokens).firstKeptEntryIndex;
    if (keptIdx <= boundaryStart || keptIdx >= entries.length || !entries.slice(boundaryStart, keptIdx).some(isVisible)) {
      return undefined;
    }
    firstKeptEntryId = entries[keptIdx]?.sourceEntry.id ?? null;
    if (!firstKeptEntryId) return undefined;
  }

  const hasKeptSuffix = firstKeptEntryId !== null && entries.slice(keptIdx, entries.length).some(isVisible);
  const tokensBefore =
    tokensBeforeOverride ?? projection.messages.reduce((sum, m) => sum + estimateTokens(m), 0);
  const prevSource = prevIdx >= 0 ? entries[prevIdx].sourceEntry : undefined;
  const previousV2 = prevSource ? findLatestRemoteV2([prevSource], targetModel) : undefined;
  const prevPreIds = new Set<string>();
  if (prevSource) {
    const bIdx = branchEntries.findIndex((e) => e.id === prevSource.id);
    for (let i = 0; i < bIdx; i++) prevPreIds.add(branchEntries[i].id);
  }
  const includePrevTags = Boolean(previousV2?.hasTaggedSuffix);

  return {
    firstKeptEntryId,
    hasKeptSuffix,
    tokensBefore,
    fullMessages: projectSliceWithPreviousSuffixTags(entries.slice(sliceStart, entries.length), includePrevTags, prevPreIds),
    evictedPrefixMessages: projectSliceWithPreviousSuffixTags(entries.slice(sliceStart, keptIdx), includePrevTags, prevPreIds),
    windowEntries: entries.slice(boundaryStart, entries.length),
    previousV2,
    previousSkills: extractStoredSkills(prevSource),
  };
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

async function triageSkills(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  model: Model<Api>,
  plan: CompactionPlan,
  signal: AbortSignal | undefined,
): Promise<SkillLedgerItem[]> {
  const candidates = collectCandidateSkills(plan.windowEntries, plan.previousSkills, pi.getCommands());
  if (candidates.length === 0) return [];

  const prevByName = new Map(plan.previousSkills.map((s) => [s.name, s]));
  const lines = candidates.map((name) => {
    const prev = prevByName.get(name);
    return prev ? `- ${name} (previous: ${prev.status} -- ${prev.note})` : `- ${name}`;
  });
  const promptMessage: Message = {
    role: "user",
    content: [{ type: "text", text: `${SKILL_TRIAGE_HEADER}\n\nSkills to classify:\n${lines.join("\n")}` }],
    timestamp: Date.now(),
  };
  const res = await safeStream(ctx, model, [...plan.fullMessages, promptMessage], {
    toolChoice: "none",
    reasoning: "low",
    sessionId: ctx.sessionManager.getSessionId(),
    signal,
    onPayload: (raw) => injectRemoteV2Blob(raw, plan.previousV2),
  });
  if (res?.usage) {
    pi.appendUsage({ kind: "skill_triage", provider: model.provider, model: model.id, usage: res.usage });
  }
  return parseSkillTriage(res?.stopReason === "stop" ? contentText(res.content) : "", candidates, plan.previousSkills);
}

async function tryOpenAiRemoteV2(
  ctx: ExtensionContext,
  model: Model<Api>,
  plan: CompactionPlan,
  skills: SkillLedgerItem[],
  signal: AbortSignal | undefined,
  trigger: string,
): Promise<CompactionOutcome | undefined> {
  if (!isOpenAiResponsesApi(model.api)) return undefined;
  let captured: { id?: string; encrypted_content: string } | undefined;
  const res = await safeStream(ctx, model, plan.fullMessages, {
    reasoning: ctx.thinkingLevel && ctx.thinkingLevel !== "off" ? ctx.thinkingLevel : undefined,
    sessionId: ctx.sessionManager.getSessionId(),
    signal,
    transport: "sse",
    onPayload: (raw) => {
      const base = (injectRemoteV2Blob(raw, plan.previousV2) ?? raw) as Record<string, unknown>;
      if (!Array.isArray(base.input)) return undefined;
      const nextInput = [...base.input];
      while (nextInput.length > 0 && (nextInput[nextInput.length - 1] as { type?: string })?.type === "configuration_update") {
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
      if (ev?.type === "response.output_item.done" && ev.item?.type === "compaction" && ev.item.encrypted_content) {
        captured = { id: ev.item.id, encrypted_content: ev.item.encrypted_content };
      } else if (ev?.type === "response.completed" && !captured) {
        const item = (ev.response?.output ?? []).find((out) => out?.type === "compaction" && out.encrypted_content);
        if (item?.encrypted_content) captured = { id: item.id, encrypted_content: item.encrypted_content };
      }
    },
  });
  if (!res || res.stopReason !== "stop" || !captured?.encrypted_content) return undefined;

  const marker = "[OpenAI Remote V2 encrypted compaction " + (captured.id ?? String(Date.now())) + "]";
  const skillLedger = formatSkillLedger(skills);
  return {
    summary: skillLedger ? `${marker}\n\n${skillLedger}` : marker,
    firstKeptEntryId: plan.firstKeptEntryId,
    tokensBefore: plan.tokensBefore,
    usage: res.usage,
    details: {
      kind: "openai-remote-v2",
      marker,
      provider: model.provider,
      api: model.api,
      model: model.id,
      id: captured.id,
      encryptedContent: captured.encrypted_content,
      trigger,
      hasTaggedSuffix: plan.hasKeptSuffix,
      ...(skillLedger ? { skillLedger } : {}),
      ...(skills.length > 0 ? { skills } : {}),
    },
  };
}

async function runCompaction(
  pi: ExtensionAPI,
  ctx: ExtensionContext,
  plan: CompactionPlan,
  customInstructions: string | undefined,
  signal: AbortSignal | undefined,
  trigger: string,
): Promise<CompactionOutcome | undefined> {
  const model = ctx.model;
  if (!model) return undefined;

  const skills = await triageSkills(pi, ctx, model, plan, signal);
  if (signal?.aborted) return undefined;

  const trimmedCustom = customInstructions?.trim();
  if (!trimmedCustom) {
    const v2Result = await tryOpenAiRemoteV2(ctx, model, plan, skills, signal, trigger);
    if (v2Result || signal?.aborted) return v2Result;
  }

  const promptText = trimmedCustom
    ? SUMMARIZE_PROMPT + "\n\nAdditional focus: " + trimmedCustom
    : SUMMARIZE_PROMPT;
  const res = await safeStream(
    ctx,
    model,
    [...plan.evictedPrefixMessages, { role: "user", content: [{ type: "text", text: promptText }], timestamp: Date.now() }],
    {
      toolChoice: "none",
      reasoning: "low",
      sessionId: ctx.sessionManager.getSessionId(),
      signal,
      onPayload: (raw) => injectRemoteV2Blob(raw, plan.previousV2),
    },
  );
  if (!res || res.stopReason !== "stop") return undefined;
  const summaryText = stripThinkBlocks(contentText(res.content)).trim();
  if (!summaryText) return undefined;
  const skillLedger = formatSkillLedger(skills);
  return {
    summary: skillLedger ? `${summaryText}\n\n${skillLedger}` : summaryText,
    firstKeptEntryId: plan.firstKeptEntryId,
    tokensBefore: plan.tokensBefore,
    usage: res.usage,
    details: {
      kind: "warm-prefix-summary",
      provider: model.provider,
      api: model.api,
      model: model.id,
      trigger,
      ...(skills.length > 0 ? { skills } : {}),
    },
  };
}

export function createSelfCompactExtension(options: SelfCompactOptions = {}) {
  return function piSelfCompact(pi: ExtensionAPI): void {
    pi.on("context", (event, ctx) => {
      const next = bracketContextSuffixMessages(event.messages, ctx.sessionManager.getBranch(), ctx.model);
      return next ? { messages: next } : undefined;
    });

    pi.on("before_provider_request", (event, ctx) => {
      const latestV2 = findLatestRemoteV2(ctx.sessionManager.getBranch(), ctx.model);
      return injectRemoteV2Blob(event.payload, latestV2);
    });

    pi.on("session_before_compact", async (event, ctx) => {
      const budgets = resolveCompactionBudgets(options, pi.getSettings(), ctx.model);
      let plan = buildCompactionPlan(
        event.branchEntries,
        budgets.keepRecentTokens,
        event.preparation.tokensBefore,
        ctx.model,
      );
      if (!plan && event.reason === "overflow" && budgets.keepRecentTokens > 0) {
        plan = buildCompactionPlan(event.branchEntries, 0, event.preparation.tokensBefore, ctx.model);
      }
      if (!plan) return { cancel: true };
      const out = await runCompaction(pi, ctx, plan, event.customInstructions, event.signal, event.reason);
      if (!out) return event.signal.aborted ? { cancel: true } : undefined;
      return {
        compaction: {
          summary: out.summary,
          firstKeptEntryId: out.firstKeptEntryId as unknown as string,
          tokensBefore: out.tokensBefore,
          usage: out.usage,
          details: out.details,
        },
      };
    });

    pi.on("turn_end", async (event, ctx) => {
      const model = ctx.model;
      const rawSettings = pi.getSettings();
      const compactionSettings = rawSettings.compaction;
      if (event.outcome !== "completed" || !model || compactionSettings?.enabled === false) return undefined;

      const budgets = resolveCompactionBudgets(options, rawSettings, model);
      const reported = ctx.getContextUsage()?.tokens;
      const liveTokens =
        typeof reported === "number" && reported > 0
          ? reported
          : event.context.contextMessages.reduce((sum, msg) => sum + estimateTokens(msg), 0);
      const reserve = compactionSettings?.reserveTokens ?? DEFAULT_COMPACTION_SETTINGS.reserveTokens;
      const windowCeiling = model.contextWindow > reserve ? model.contextWindow - reserve : budgets.thresholdTokens;
      const ceiling = budgets.thresholdTokens < windowCeiling ? budgets.thresholdTokens : windowCeiling;
      if (liveTokens < ceiling) return undefined;

      const plan = buildCompactionPlan(
        ctx.sessionManager.getBranch(),
        budgets.keepRecentTokens,
        liveTokens,
        model,
      );
      if (!plan) return undefined;
      const result = await runCompaction(pi, ctx, plan, undefined, ctx.signal, "threshold");
      if (!result) return undefined;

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
