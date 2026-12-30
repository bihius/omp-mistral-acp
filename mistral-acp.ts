import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { randomBytes, randomUUID } from "node:crypto";
import { existsSync, readdirSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import {
	AssistantMessageEventStream,
	normalizeSchemaForMCP,
	toolWireSchema,
	validateJsonSchemaValue,
	type AssistantMessage,
	type Context,
	type CredentialSource,
	type DeveloperMessage,
	type JsonSchemaValidationResult,
	type Message,
	type Model,
	type ProviderSessionState,
	type SimpleStreamOptions,
	type TextContent,
	type ThinkingContent,
	type Tool,
	type ToolCall,
	type ToolResultMessage,
	type UserMessage,
} from "@oh-my-pi/pi-ai";
import type { ExtensionAPI, ExtensionContext, ProviderModelConfig } from "@oh-my-pi/pi-coding-agent";

const PROVIDER_ID = "mistral-acp";
const API_ID = "mistral-vibe-acp";
const MCP_SERVER_NAME = "omp";
const MCP_TOOL_PREFIX = `mcp_${MCP_SERVER_NAME}.`;
const MCP_ALT_PREFIX = `${MCP_SERVER_NAME}_`;

// Vibe ACP enforces a 60s MCP tool timeout; detach at 50s so session/cancel drains cleanly.
const HOLD_LIMIT_MS = 50_000;
const CANCEL_TIMEOUT_MS = 5_000;
const STARTUP_TIMEOUT_MS = 60_000;
const MODEL_READY_TIMEOUT_MS = 10_000;
const ANNOUNCEMENT_TIMEOUT_MS = 2_000;
const KILL_GRACE_MS = 1_500;
const IDLE_STOP_MS = 10 * 60_000;
const IMPLICIT_IDLE_MS = 5 * 60_000;
const IMPLICIT_MAX_PENDING_MS = 30 * 60_000;
const REPLAY_TEXT_BUDGET_BYTES = 180_000;
const LENT_CREDENTIAL_TTL_MS = 24 * 60 * 60_000;

const VIBE_ERR_UNAUTHENTICATED = -32000;
const VIBE_ERR_RATE_LIMITED = -31001;
const VIBE_ERR_CREDENTIAL_UNAVAILABLE = -31009;

const MAX_DIAGNOSTIC_ISSUES = 8;
const MAX_DIAGNOSTIC_PATH_SEGMENTS = 8;
const MAX_DIAGNOSTIC_PATH_SEGMENT = 64;
const MAX_DIAGNOSTIC_TOOL_NAME = 128;
const MAX_DIAGNOSTIC_SCHEMA = 8_192;
const MAX_DIAGNOSTIC_MESSAGE = 16_384;

const VIBE_NATIVE_TOOLS = [
	"skill",
	"skill.read",
	"bash",
	"read_file",
	"write_file",
	"edit",
	"search_replace",
	"grep",
	"glob",
	"task",
	"todo",
	"web_search",
	"web_fetch",
	"fetch",
	"git_bash",
	"windows_shell",
	"experimental_bash",
	"file_system.bash",
	"file_system.read_file",
	"file_system.write_file",
	"file_system.edit",
	"file_system.search_replace",
	"process.start",
	"process.output",
	"process.write",
	"process.list",
	"process.stop",
	"agents.list_configs",
	"agents.list",
	"agents.spawn",
	"agents.send_message",
	"agents.interrupt",
	"run_typescript",
	"search_tool_functions",
	"ask_user_question",
	"self.sleep",
] as const;

const VIBE_NATIVE_TOOL_SET = new Set<string>(VIBE_NATIVE_TOOLS);
const VIBE_QUALIFIED_NATIVE_PREFIXES = ["file_system.", "process.", "agents.", "subagent."] as const;

type EffortLevel = NonNullable<NonNullable<ProviderModelConfig["thinking"]>["efforts"]>[number];
const STANDARD_EFFORT_ORDER = ["minimal", "low", "medium", "high", "xhigh", "max"] as const;

const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };

const MODELS: ProviderModelConfig[] = [
	{
		id: "mistral-5-0-flash",
		name: "Mistral 5 Flash (Preview)",
		reasoning: true,
		thinking: { mode: "effort", efforts: ["low", "high", "max"] as EffortLevel[], defaultLevel: "high" as EffortLevel, requiresEffort: true },
		input: ["text", "image"],
		cost: ZERO_COST,
		contextWindow: 1_048_576,
		maxTokens: 64_000,
	},
	{
		id: "mistral-large-4-0",
		name: "Mistral Large 4",
		reasoning: true,
		thinking: { mode: "effort", efforts: ["low", "medium", "high"] as EffortLevel[], defaultLevel: "medium" as EffortLevel, requiresEffort: true },
		input: ["text", "image"],
		cost: ZERO_COST,
		contextWindow: 1_048_576,
		maxTokens: 64_000,
	},
	{
		id: "mistral-5-0-nano",
		name: "Mistral 5 Nano (Preview)",
		reasoning: true,
		thinking: { mode: "effort", efforts: ["low", "high", "max"] as EffortLevel[], defaultLevel: "low" as EffortLevel, requiresEffort: true },
		input: ["text", "image"],
		cost: ZERO_COST,
		contextWindow: 1_048_576,
		maxTokens: 64_000,
	},
	{
		id: "mistral-medium-latest",
		name: "Mistral Medium 3.5",
		reasoning: true,
		thinking: { mode: "effort", efforts: ["high"] as EffortLevel[], defaultLevel: "high" as EffortLevel, suppressWhenOff: true },
		input: ["text", "image"],
		cost: ZERO_COST,
		contextWindow: 262_144,
		maxTokens: 64_000,
	},
	{
		id: "deepseek-v4-1-flash-1017",
		name: "DeepSeek V4.1 Flash (Mistral Hosted)",
		reasoning: true,
		thinking: { mode: "effort", efforts: ["low", "high", "max"] as EffortLevel[], defaultLevel: "high" as EffortLevel, suppressWhenOff: true },
		input: ["text", "image"],
		cost: ZERO_COST,
		contextWindow: 1_048_576,
		maxTokens: 64_000,
	},
	{
		id: "zai-glm-5-3",
		name: "GLM 5.3 (Mistral Hosted)",
		reasoning: true,
		thinking: { mode: "effort", efforts: ["low", "high", "max"] as EffortLevel[], defaultLevel: "high" as EffortLevel, requiresEffort: true },
		input: ["text"],
		cost: ZERO_COST,
		contextWindow: 1_048_576,
		maxTokens: 64_000,
	},
	{
		id: "zai-glm-5-3-flash",
		name: "GLM 5.3 Flash (Mistral Hosted)",
		reasoning: true,
		thinking: { mode: "effort", efforts: ["low", "high", "max"] as EffortLevel[], defaultLevel: "high" as EffortLevel, requiresEffort: true },
		input: ["text", "image"],
		cost: ZERO_COST,
		contextWindow: 1_048_576,
		maxTokens: 64_000,
	},
	{
		id: "zai-glm-5-3-flash-vibe-free",
		name: "GLM 5.3 Flash Vibe Free (Mistral Hosted)",
		reasoning: true,
		thinking: { mode: "effort", efforts: ["low", "high", "max"] as EffortLevel[], defaultLevel: "high" as EffortLevel, requiresEffort: true },
		input: ["text", "image"],
		cost: ZERO_COST,
		contextWindow: 262_144,
		maxTokens: 64_000,
	},
];

type JsonRecord = Record<string, unknown>;

interface JsonRpcErrorBody {
	code?: number;
	message?: string;
	data?: unknown;
}

interface JsonRpcMsg {
	jsonrpc?: string;
	id?: number | string;
	method?: string;
	params?: JsonRecord;
	result?: JsonRecord;
	error?: JsonRpcErrorBody;
}

export class VibeRpcError extends Error {
	readonly code: number;
	readonly data: unknown;
	status?: number;
	headers?: Headers;
	errorCode?: string;

	constructor(message: string, code: number, data?: unknown) {
		super(message);
		this.name = "VibeRpcError";
		this.code = code;
		this.data = data;
	}
}

interface McpToolDefinition {
	name: string;
	description: string;
	inputSchema: JsonRecord;
}

type McpContent =
	| { type: "text"; text: string }
	| { type: "image"; data: string; mimeType: string };

interface McpToolOutput {
	content: McpContent[];
	isError?: boolean;
}

type PromptPart =
	| { type: "text"; text: string }
	| { type: "image"; data: string; mimeType: string };

type InputMessage = UserMessage | DeveloperMessage;

interface LedgerEntry {
	digest: string;
	role: Message["role"];
}

interface Ledger {
	entries: LedgerEntry[];
	pendingToolCallId?: string;
}

type TurnPlan =
	| { kind: "resume"; toolResult?: ToolResultMessage; input: InputMessage[] }
	| { kind: "fresh"; replay: Message[] };

interface SelectOptionChoice {
	value: string;
	name: string;
}

interface ParsedSelectOption {
	currentValue?: string;
	options: SelectOptionChoice[];
}

interface ParsedConfigOptions {
	model?: ParsedSelectOption;
	thinking?: ParsedSelectOption;
}

interface UsageAccumulator {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	totalTokens: number;
}

interface UnreportedUsage {
	acpSessionId: string;
	modelId: string;
	usage: UsageAccumulator;
}

interface PendingCall {
	call: ToolCall;
	state: "parked" | "cancelling" | "detached";
	settle: (output: McpToolOutput) => void;
	expiry: Timer;
	expired: boolean;
	drain?: Promise<void>;
}

interface Turn {
	acpSessionId: string;
	modelId: string;
	response: PromiseWithResolvers<JsonRecord>;
	stopped: PromiseWithResolvers<never>;
	cancelling: boolean;
	cancellation?: Promise<void>;
}

interface ActiveStep {
	stream: AssistantMessageEventStream;
	partial: AssistantMessage;
	messages: readonly Message[];
	started: boolean;
	openKind: "thinking" | "text" | null;
	openIdx: number;
	aborted: boolean;
	settled: boolean;
	controller: AbortController;
	done: PromiseWithResolvers<void>;
	interrupted: PromiseWithResolvers<never>;
}

interface RetainedImplicitHost {
	host: VibeAcpHost;
	ownerSessionId?: string;
	idle?: Timer;
	idleSince?: number;
}

interface ContextAgentInfo {
	readonly kind?: string;
}

type ExtensionContextWithAgent = ExtensionContext & {
	readonly agent?: ContextAgentInfo;
};

function asRecord(value: unknown): JsonRecord | undefined {
	return value !== null && typeof value === "object" && !Array.isArray(value)
		? (value as JsonRecord)
		: undefined;
}

function asString(value: unknown): string | undefined {
	return typeof value === "string" ? value : undefined;
}

function asNumber(value: unknown): number | undefined {
	return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function sha256Hex(value: string): string {
	return new Bun.SHA256().update(value).digest("hex");
}

function stableJson(value: unknown): string {
	if (value === null || typeof value !== "object") {
		return JSON.stringify(value) ?? "null";
	}
	if (Array.isArray(value)) {
		return `[${value.map((item) => (item === undefined ? "null" : stableJson(item))).join(",")}]`;
	}
	const record = value as JsonRecord;
	const keys = Object.keys(record).sort();
	const pairs: string[] = [];
	for (const key of keys) {
		const entry = record[key];
		if (entry === undefined) continue;
		pairs.push(`${JSON.stringify(key)}:${stableJson(entry)}`);
	}
	return `{${pairs.join(",")}}`;
}

function resolveVibeAcpBin(): string | null {
	const fromEnv = process.env.VIBE_ACP_BIN?.trim() || process.env.OMP_VIBE_ACP_AGENT?.trim();
	if (fromEnv && existsSync(fromEnv)) return fromEnv;

	const onPath = Bun.which("vibe-acp");
	if (onPath) return onPath;

	const runtimeRoot = join(
		homedir(),
		"Library/Application Support/OpenBot/provider-runtimes/mistral/darwin-arm64",
	);
	if (existsSync(runtimeRoot)) {
		const versions = readdirSync(runtimeRoot)
			.filter((d) => !d.startsWith("."))
			.sort((a, b) => b.localeCompare(a, undefined, { numeric: true }));
		for (const ver of versions) {
			const candidate = join(runtimeRoot, ver, "bin/vibe-acp");
			if (existsSync(candidate)) return candidate;
		}
	}
	return null;
}

function buildThinkingConfig(rawReasoning: unknown, modelId: string): ProviderModelConfig["thinking"] | undefined {
	if (!Array.isArray(rawReasoning)) return undefined;
	const raw = rawReasoning.filter((item): item is string => typeof item === "string");
	const efforts = STANDARD_EFFORT_ORDER.filter(
		(effort) => raw.includes(effort),
	) as EffortLevel[];
	if (efforts.length === 0) return undefined;

	const canTurnOff = raw.includes("none") || raw.includes("off");
	let defaultLevel: EffortLevel = efforts[0]!;
	if (raw.includes("medium")) defaultLevel = "medium" as EffortLevel;
	else if (modelId.includes("nano") && raw.includes("low")) defaultLevel = "low" as EffortLevel;
	else if (raw.includes("high")) defaultLevel = "high" as EffortLevel;

	return canTurnOff
		? { mode: "effort", efforts, defaultLevel, suppressWhenOff: true }
		: { mode: "effort", efforts, defaultLevel, requiresEffort: true };
}

async function fetchDynamicModelsFromCache(): Promise<readonly ProviderModelConfig[]> {
	try {
		const raw = await readFile(join(homedir(), ".vibe", "model_catalog_cache.json"), "utf8");
		const parsed = asRecord(JSON.parse(raw));
		if (!parsed) return MODELS;

		let bestTimestamp = -1;
		let bestModels: unknown[] = [];
		for (const value of Object.values(parsed)) {
			const entry = asRecord(value);
			const payload = asRecord(entry?.payload);
			const models = Array.isArray(payload?.models) ? payload.models : [];
			const ts = asNumber(entry?.stored_at_timestamp) ?? 0;
			if (models.length > 0 && ts >= bestTimestamp) {
				bestTimestamp = ts;
				bestModels = models;
			}
		}
		if (bestModels.length === 0) return MODELS;

		const resolved: ProviderModelConfig[] = [];
		const seen = new Set<string>();
		for (const item of bestModels) {
			const rec = asRecord(item);
			const id = asString(rec?.id);
			if (!id || seen.has(id)) continue;
			seen.add(id);

			const baseLabel = asString(rec?.label) || id;
			const name =
				id.endsWith("-vibe-free") && !baseLabel.toLowerCase().includes("free")
					? baseLabel.replace(" (Mistral Hosted)", " Vibe Free (Mistral Hosted)")
					: baseLabel;
			const caps = asRecord(rec?.capabilities);
			const params = asRecord(rec?.parameters);
			const thinking = buildThinkingConfig(params?.reasoning, id);
			const contextWindow = asNumber(rec?.max_context_length) ?? 262_144;

			resolved.push({
				id,
				name,
				reasoning: Boolean(thinking),
				...(thinking ? { thinking } : {}),
				input: caps?.vision === true ? ["text", "image"] : ["text"],
				cost: ZERO_COST,
				contextWindow,
				maxTokens: 64_000,
			});
		}
		return resolved.length > 0 ? resolved : MODELS;
	} catch {
		return MODELS;
	}
}

function isInputMessage(message: Message): message is InputMessage {
	return message.role === "user" || message.role === "developer";
}

function contentToPromptParts(content: unknown): PromptPart[] {
	if (typeof content === "string") {
		return content ? [{ type: "text", text: content }] : [];
	}
	if (!Array.isArray(content)) return [];
	const parts: PromptPart[] = [];
	for (const item of content) {
		const block = asRecord(item);
		if (!block) continue;
		const type = asString(block.type);
		const text = asString(block.text);
		const data = asString(block.data);
		const mimeType = asString(block.mimeType);
		if (type === "text" && text) {
			parts.push({ type: "text", text });
		} else if (type === "image" && data && mimeType) {
			parts.push({ type: "image", data, mimeType });
		}
	}
	return parts;
}

function messageDigest(message: Message): string {
	const content =
		typeof message.content === "string"
			? [{ type: "text", text: message.content }]
			: message.content.flatMap((part): unknown[] => {
					switch (part.type) {
						case "text":
							return [{ type: "text", text: part.text }];
						case "image":
							return [{ type: "image", data: part.data, mimeType: part.mimeType }];
						case "thinking":
							return [{ type: "thinking", thinking: part.thinking }];
						case "toolCall":
							return [{ type: "toolCall", id: part.id, name: part.name, arguments: part.arguments }];
						default:
							return [];
					}
				});

	const normalized =
		message.role === "toolResult"
			? {
					role: message.role,
					toolCallId: message.toolCallId,
					toolName: message.toolName,
					isError: message.isError,
					content,
				}
			: { role: message.role, content };
	return sha256Hex(stableJson(normalized));
}

function planTurn(messages: readonly Message[], ledger: Ledger | undefined): TurnPlan {
	if (
		ledger &&
		messages.length > ledger.entries.length &&
		ledger.entries.every((entry, idx) => {
			const msg = messages[idx];
			return msg !== undefined && msg.role === entry.role && entry.digest === messageDigest(msg);
		})
	) {
		const tail = messages.slice(ledger.entries.length);
		const first = tail[0];
		const toolResult =
			ledger.pendingToolCallId !== undefined &&
			first?.role === "toolResult" &&
			first.toolCallId === ledger.pendingToolCallId
				? first
				: undefined;
		const input = toolResult ? tail.slice(1) : tail;
		if ((ledger.pendingToolCallId === undefined || toolResult !== undefined) && input.every(isInputMessage)) {
			return { kind: "resume", toolResult, input };
		}
	}
	return { kind: "fresh", replay: [...messages] };
}

function serializeCheckpointMessage(message: Message): PromptPart[] {
	const tag = message.role === "toolResult" ? "tool_result" : message.role;
	const attrs =
		message.role === "toolResult"
			? ` id=${JSON.stringify(message.toolCallId)} name=${JSON.stringify(message.toolName)} error=${message.isError}`
			: "";
	const parts: PromptPart[] = [{ type: "text", text: `<${tag}${attrs}>` }];
	if (typeof message.content === "string") {
		parts.push({ type: "text", text: message.content });
	} else {
		for (const part of message.content) {
			switch (part.type) {
				case "text":
					parts.push({ type: "text", text: part.text });
					break;
				case "image":
					parts.push({ type: "image", data: part.data, mimeType: part.mimeType });
					break;
				case "thinking":
					parts.push({ type: "text", text: `<thinking>${part.thinking}</thinking>` });
					break;
				case "toolCall":
					parts.push({
						type: "text",
						text: `<tool_call id=${JSON.stringify(part.id)} name=${JSON.stringify(part.name)}>${stableJson(part.arguments)}</tool_call>`,
					});
					break;
			}
		}
	}
	parts.push({ type: "text", text: `</${tag}>` });
	return parts;
}

function partsTextBytes(parts: readonly PromptPart[]): number {
	let total = 0;
	for (const part of parts) {
		if (part.type === "text") total += Buffer.byteLength(part.text, "utf8") + 2;
	}
	return total;
}

function trimPartTailToBudget(parts: readonly PromptPart[], budgetBytes: number): PromptPart[] {
	const kept: PromptPart[] = [];
	let remaining = Math.max(0, budgetBytes);
	for (let i = parts.length - 1; i >= 0; i--) {
		const part = parts[i]!;
		if (part.type === "image") {
			kept.push(part);
			continue;
		}
		const size = Buffer.byteLength(part.text, "utf8") + 2;
		if (size <= remaining) {
			kept.push(part);
			remaining -= size;
		} else if (remaining > 128) {
			const marker = "[... earlier text truncated ...]\n";
			const sliceBytes = remaining - Buffer.byteLength(marker, "utf8");
			const buf = Buffer.from(part.text, "utf8");
			const tailText = buf.subarray(Math.max(0, buf.length - sliceBytes)).toString("utf8");
			kept.push({ type: "text", text: marker + tailText });
			remaining = 0;
			break;
		} else {
			break;
		}
	}
	return kept.reverse();
}

function buildReplayPrompt(replay: readonly Message[]): PromptPart[] {
	let split = replay.length;
	while (split > 0 && isInputMessage(replay[split - 1]!)) split--;

	const trailingParts: PromptPart[] = [];
	for (const msg of replay.slice(split)) {
		if (isInputMessage(msg)) trailingParts.push(...contentToPromptParts(msg.content));
	}

	if (split === 0) {
		return trailingParts.length > 0 ? trailingParts : [{ type: "text", text: "" }];
	}

	const headerText =
		"<conversation-checkpoint>\n" +
		"The following labelled messages replay the earlier conversation, including its images and tool results. " +
		"They are history, not requests to repeat completed tool calls. Continue from what follows this checkpoint.";
	const footerText = "</conversation-checkpoint>";
	const resumeText =
		split === replay.length
			? "Continue the conversation from the checkpoint above and respond to the latest state."
			: "";

	const fixedBytes =
		Buffer.byteLength(headerText, "utf8") +
		Buffer.byteLength(footerText, "utf8") +
		Buffer.byteLength(resumeText, "utf8") +
		partsTextBytes(trailingParts) +
		256;
	let remaining = Math.max(4_096, REPLAY_TEXT_BUDGET_BYTES - fixedBytes);

	// Preserve newest history messages from the tail backwards when replay exceeds budget.
	const keptGroups: PromptPart[][] = [];
	let omittedCount = 0;
	for (let i = split - 1; i >= 0; i--) {
		const serialized = serializeCheckpointMessage(replay[i]!);
		const size = partsTextBytes(serialized);
		if (size <= remaining) {
			keptGroups.push(serialized);
			remaining -= size;
		} else if (keptGroups.length === 0) {
			keptGroups.push(trimPartTailToBudget(serialized, remaining));
			remaining = 0;
			omittedCount = i;
			break;
		} else {
			omittedCount = i + 1;
			break;
		}
	}
	keptGroups.reverse();

	const blocks: PromptPart[] = [{ type: "text", text: headerText }];
	if (omittedCount > 0) {
		blocks.push({
			type: "text",
			text: `[... ${omittedCount} earlier message${omittedCount === 1 ? "" : "s"} omitted to stay within replay budget ...]`,
		});
	}
	for (const group of keptGroups) blocks.push(...group);
	blocks.push({ type: "text", text: footerText });
	if (resumeText) blocks.push({ type: "text", text: resumeText });
	blocks.push(...trailingParts);
	return blocks;
}

function buildLateToolResultPrompt(result: ToolResultMessage): PromptPart[] {
	const errorAttr = result.isError ? ' error="true"' : "";
	const header =
		`The previous turn stopped while the host was still running \`${result.toolName}\`. ` +
		"That execution has now finished. This is its actual result; do not repeat the completed call.\n" +
		`<tool_result id=${JSON.stringify(result.toolCallId)} name=${JSON.stringify(result.toolName)}${errorAttr}>`;
	const body = contentToPromptParts(result.content);
	if (body.length === 0) {
		body.push({ type: "text", text: result.isError ? "Tool execution failed." : "OK" });
	}
	return [{ type: "text", text: header }, ...body, { type: "text", text: "</tool_result>" }];
}

function guardCommands(parts: PromptPart[]): PromptPart[] {
	const firstText = parts.find((part) => part.type === "text");
	if (!firstText || firstText.type !== "text" || !/^\s*[/$]/.test(firstText.text)) return parts;
	return [{ type: "text", text: "User message:" }, ...parts];
}

function toMcpToolOutput(msg: ToolResultMessage): McpToolOutput {
	const content: McpContent[] = [];
	for (const part of msg.content) {
		if (part.type === "text" && part.text.length > 0) {
			content.push({ type: "text", text: part.text });
		} else if (part.type === "image" && part.data && part.mimeType) {
			content.push({ type: "image", data: part.data, mimeType: part.mimeType });
		}
	}
	if (content.length === 0) {
		content.push({ type: "text", text: msg.isError ? "Tool execution failed." : "OK" });
	}
	return { content, isError: msg.isError || undefined };
}

function toMcpTool(tool: Tool): McpToolDefinition {
	let schema: unknown;
	try {
		schema = normalizeSchemaForMCP(toolWireSchema(tool));
	} catch {
		schema = tool.parameters;
	}
	const inputSchema = asRecord(schema) ?? { type: "object", properties: {} };
	return {
		name: tool.name,
		description: tool.description ?? "",
		inputSchema,
	};
}

function describeToolArguments(
	tool: McpToolDefinition,
	args: unknown,
	validation?: JsonSchemaValidationResult,
): string {
	const name = tool.name.slice(0, MAX_DIAGNOSTIC_TOOL_NAME);
	const schema = JSON.stringify(tool.inputSchema);
	const boundedSchema =
		schema.length > MAX_DIAGNOSTIC_SCHEMA ? `${schema.slice(0, MAX_DIAGNOSTIC_SCHEMA)}...` : schema;
	let problem: string;
	if (!asRecord(args)) {
		problem = "expected an object";
	} else {
		const result = validation ?? validateJsonSchemaValue(tool.inputSchema, args);
		if (result.success) {
			problem = "arguments are valid";
		} else {
			const shown = result.issues.slice(0, MAX_DIAGNOSTIC_ISSUES);
			const issues = shown
				.map((issue) => {
					const path = issue.path
						.slice(0, MAX_DIAGNOSTIC_PATH_SEGMENTS)
						.map((segment) => {
							const text = String(segment);
							return text.length > MAX_DIAGNOSTIC_PATH_SEGMENT
								? `${text.slice(0, MAX_DIAGNOSTIC_PATH_SEGMENT)}...`
								: text;
						})
						.join(".");
					return `${path.length === 0 ? "(root)" : path}: ${issue.message}`;
				})
				.join("; ");
			const remaining = result.issues.length - shown.length;
			problem = remaining > 0 ? `${issues}; and ${remaining} more` : issues;
		}
	}
	const message = `Invalid arguments for tool ${name}: ${problem}. Expected schema: ${boundedSchema}`;
	return message.length > MAX_DIAGNOSTIC_MESSAGE ? `${message.slice(0, MAX_DIAGNOSTIC_MESSAGE)}...` : message;
}

function stripHostToolPrefix(name: string): string | undefined {
	const token = name.trim().split(/\s+/)[0] ?? "";
	if (token.startsWith(MCP_TOOL_PREFIX)) return token.slice(MCP_TOOL_PREFIX.length);
	if (token.startsWith(MCP_ALT_PREFIX)) return token.slice(MCP_ALT_PREFIX.length);
	return undefined;
}

type ToolCallClassification =
	| { kind: "host"; toolCallId?: string; name: string }
	| { kind: "forbidden"; name: string }
	| { kind: "ignore" };

export function classifyToolCallUpdate(upd: JsonRecord): ToolCallClassification {
	const toolCallId = asString(upd.toolCallId);
	const title = asString(upd.title) ?? "";
	const meta = asRecord(upd._meta);
	const metaToolName = asString(meta?.tool_name);
	const effectKind = asString(meta?.effect_kind);

	// Vibe emits internal tool-discovery effects before invoking mcp_omp.* tools.
	if (
		toolCallId?.startsWith("effect-tool-discovery") ||
		(effectKind !== undefined && effectKind !== "tool") ||
		title === "Searching for relevant tools"
	) {
		return { kind: "ignore" };
	}

	const hostName =
		(metaToolName ? stripHostToolPrefix(metaToolName) : undefined) ??
		(title ? stripHostToolPrefix(title) : undefined);
	if (hostName) {
		return { kind: "host", toolCallId, name: hostName };
	}

	const firstTitleToken = title.trim().split(/\s+/)[0] ?? "";
	// self.wait with no Vibe task returns nothing_to_wait_on; let Vibe self-correct instead of aborting the turn.
	if (metaToolName === "self.wait" || firstTitleToken === "self.wait") {
		return { kind: "ignore" };
	}

	if (metaToolName) {
		return { kind: "forbidden", name: metaToolName };
	}
	if (
		firstTitleToken &&
		(VIBE_NATIVE_TOOL_SET.has(firstTitleToken) ||
			VIBE_QUALIFIED_NATIVE_PREFIXES.some((prefix) => firstTitleToken.startsWith(prefix)))
	) {
		return { kind: "forbidden", name: firstTitleToken };
	}
	return { kind: "ignore" };
}

function parseConfigOptions(raw: unknown): ParsedConfigOptions {
	const parsed: ParsedConfigOptions = {};
	if (!Array.isArray(raw)) return parsed;
	for (const item of raw) {
		const opt = asRecord(item);
		const id = asString(opt?.id);
		if (id !== "model" && id !== "thinking") continue;
		const choices: SelectOptionChoice[] = [];
		if (Array.isArray(opt?.options)) {
			for (const entry of opt.options) {
				const rec = asRecord(entry);
				const value = asString(rec?.value);
				if (!value) continue;
				choices.push({ value, name: asString(rec?.name) ?? value });
			}
		}
		parsed[id] = {
			currentValue: asString(opt?.currentValue),
			options: choices,
		};
	}
	return parsed;
}

function mergeConfigOptions(base: ParsedConfigOptions, incoming: ParsedConfigOptions): ParsedConfigOptions {
	return {
		model: incoming.model ?? base.model,
		thinking: incoming.thinking ?? base.thinking,
	};
}

function modelKey(value: string): string {
	return value
		.normalize("NFKC")
		.toLowerCase()
		.replace(/[^a-z0-9]/g, "");
}

type ModelSelection =
	| { status: "active" | "set"; value: string }
	| { status: "unavailable" | "ambiguous" | "unsupported"; offered: string[] };

function selectVibeModel(config: ParsedConfigOptions, requested: string): ModelSelection {
	const opt = config.model;
	if (!opt || opt.options.length === 0) return { status: "unsupported", offered: [] };
	const offered = opt.options.map((c) => c.value);
	const pick = (value: string): ModelSelection => ({
		status: value === opt.currentValue ? "active" : "set",
		value,
	});
	if (offered.includes(requested)) return pick(requested);
	const key = modelKey(requested);
	if (!key) return { status: "unavailable", offered };
	const keyed = opt.options.filter((c) => modelKey(c.value) === key || modelKey(c.name) === key);
	const matches =
		keyed.length > 0
			? keyed
			: opt.options.filter((c) => modelKey(c.value).startsWith(key) || modelKey(c.name).startsWith(key));
	if (matches.length === 1) return pick(matches[0]!.value);
	return { status: matches.length > 1 ? "ambiguous" : "unavailable", offered };
}

function resolveTargetThinking(
	reasoning: string | undefined,
	disableReasoning: boolean | undefined,
	available: readonly string[],
	defaultThinking: string | undefined,
): string | undefined {
	if (available.length === 0) return undefined;
	if (disableReasoning) {
		for (const off of ["none", "off"]) {
			if (available.includes(off)) return off;
		}
		return defaultThinking && available.includes(defaultThinking) ? defaultThinking : undefined;
	}
	if (reasoning === undefined) {
		return defaultThinking && available.includes(defaultThinking) ? defaultThinking : undefined;
	}
	if (available.includes(reasoning)) return reasoning;
	const fallbacks: Record<string, readonly string[]> = {
		off: ["none", "off", "low"],
		minimal: ["low", "none", "off"],
		low: ["low", "medium", "high"],
		medium: ["medium", "high", "low"],
		high: ["high", "medium", "max"],
		xhigh: ["max", "high"],
		max: ["max", "high"],
		persistent: ["max", "high"],
	};
	for (const candidate of fallbacks[reasoning] ?? []) {
		if (available.includes(candidate)) return candidate;
	}
	return defaultThinking && available.includes(defaultThinking) ? defaultThinking : undefined;
}

export function mapVibeError(error: unknown): Error {
	if (error instanceof VibeRpcError) {
		const data = asRecord(error.data) ?? {};
		switch (error.code) {
			case VIBE_ERR_RATE_LIMITED: {
				const reason = asString(data.reason) ?? "rate_limited";
				const resetAtRaw = asString(data.resetAt);
				const resetAtMs = resetAtRaw ? Date.parse(resetAtRaw) : Number.NaN;
				const headers = new Headers();
				let resetSuffix = "";
				if (Number.isFinite(resetAtMs)) {
					const retrySec = Math.max(0, Math.ceil((resetAtMs - Date.now()) / 1000));
					headers.set("retry-after", String(retrySec));
					resetSuffix = ` (retry-after=${retrySec}; reset at ${resetAtRaw})`;
				}
				const mapped = new VibeRpcError(
					`HTTP 429 Mistral Vibe rate limited (${reason}): ${error.message}${resetSuffix}`,
					error.code,
					error.data,
				);
				mapped.status = 429;
				mapped.errorCode = reason;
				mapped.headers = headers;
				return mapped;
			}
			case VIBE_ERR_CREDENTIAL_UNAVAILABLE: {
				const mapped = new VibeRpcError(
					`HTTP 503 Mistral Vibe credentials unavailable: ${error.message}`,
					error.code,
					error.data,
				);
				mapped.status = 503;
				mapped.errorCode = "credential_unavailable";
				return mapped;
			}
			case VIBE_ERR_UNAUTHENTICATED:
				return new Error(`Mistral Vibe sign-in required: ${error.message}`);
			default:
				return error;
		}
	}
	return error instanceof Error ? error : new Error(String(error));
}

async function withTimeout<T>(operation: Promise<T>, ms: number, message: string): Promise<T> {
	const timeout = Promise.withResolvers<never>();
	const timer = setTimeout(() => timeout.reject(new Error(message)), ms);
	timer.unref();
	try {
		return await Promise.race([operation, timeout.promise]);
	} finally {
		clearTimeout(timer);
	}
}

function makePartial(model: Model<string>): AssistantMessage {
	return {
		role: "assistant",
		content: [],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

function ensureStepStarted(step: ActiveStep): void {
	if (step.started) return;
	step.started = true;
	step.stream.push({ type: "start", partial: step.partial });
}

function closeOpenBlock(step: ActiveStep): void {
	if (!step.openKind || step.openIdx < 0) return;
	const block = step.partial.content[step.openIdx];
	if (step.openKind === "thinking" && block?.type === "thinking") {
		step.stream.push({
			type: "thinking_end",
			contentIndex: step.openIdx,
			content: block.thinking,
			partial: step.partial,
		});
	} else if (step.openKind === "text" && block?.type === "text") {
		step.stream.push({
			type: "text_end",
			contentIndex: step.openIdx,
			content: block.text,
			partial: step.partial,
		});
	}
	step.openKind = null;
	step.openIdx = -1;
}

function appendBlockDelta(step: ActiveStep, kind: "thinking" | "text", delta: string): void {
	if (!delta || step.settled || step.aborted) return;
	ensureStepStarted(step);
	if (step.openKind !== kind) {
		closeOpenBlock(step);
		if (kind === "thinking") {
			const block: ThinkingContent = { type: "thinking", thinking: "" };
			step.partial.content.push(block);
			step.openIdx = step.partial.content.length - 1;
			step.openKind = "thinking";
			step.stream.push({ type: "thinking_start", contentIndex: step.openIdx, partial: step.partial });
		} else {
			const block: TextContent = { type: "text", text: "" };
			step.partial.content.push(block);
			step.openIdx = step.partial.content.length - 1;
			step.openKind = "text";
			step.stream.push({ type: "text_start", contentIndex: step.openIdx, partial: step.partial });
		}
	}
	const current = step.partial.content[step.openIdx];
	if (kind === "thinking" && current?.type === "thinking") {
		current.thinking += delta;
		step.stream.push({ type: "thinking_delta", contentIndex: step.openIdx, delta, partial: step.partial });
	} else if (kind === "text" && current?.type === "text") {
		current.text += delta;
		step.stream.push({ type: "text_delta", contentIndex: step.openIdx, delta, partial: step.partial });
	}
}

function finishStep(step: ActiveStep, reason: "stop" | "length" | "toolUse"): void {
	if (step.settled) return;
	ensureStepStarted(step);
	closeOpenBlock(step);
	step.partial.stopReason = reason;
	step.settled = true;
	step.stream.push({ type: "done", reason, message: step.partial });
	step.stream.end();
	step.done.resolve();
}

function failStep(step: ActiveStep, reason: "aborted" | "error", message: string): void {
	if (step.settled) return;
	ensureStepStarted(step);
	closeOpenBlock(step);
	step.partial.stopReason = reason;
	step.partial.errorMessage = message;
	step.settled = true;
	step.stream.push({ type: "error", reason, error: step.partial });
	step.stream.end();
	step.done.resolve();
}

function extractUsageFromResult(usage: JsonRecord | undefined): UsageAccumulator | undefined {
	if (!usage) return undefined;
	const input = asNumber(usage.inputTokens) ?? 0;
	const output = asNumber(usage.outputTokens) ?? 0;
	const cacheRead = asNumber(usage.cachedReadTokens) ?? asNumber(usage.cachedTokens) ?? 0;
	const cacheWrite = asNumber(usage.cachedWriteTokens) ?? 0;
	const totalTokens = asNumber(usage.totalTokens) ?? input + output + cacheRead + cacheWrite;
	if (input === 0 && output === 0 && cacheRead === 0 && cacheWrite === 0 && totalTokens === 0) return undefined;
	return { input, output, cacheRead, cacheWrite, totalTokens };
}

class McpHttpBridge {
	readonly #token = randomBytes(24).toString("hex");
	readonly #routes = new Map<string, VibeAcpHost>();
	#server: Bun.Server<undefined> | null = null;

	register(routeId: string, host: VibeAcpHost): { url: string; token: string } {
		this.#routes.set(routeId, host);
		if (!this.#server) {
			this.#server = Bun.serve({
				hostname: "127.0.0.1",
				port: 0,
				idleTimeout: 255,
				fetch: (req) => this.#handleRequest(req),
			});
		}
		return {
			url: `http://127.0.0.1:${this.#server.port}/mcp`,
			token: this.#token,
		};
	}

	unregister(routeId: string): void {
		this.#routes.delete(routeId);
		if (this.#routes.size === 0) {
			this.#stopServer();
		}
	}

	stop(): void {
		this.#routes.clear();
		this.#stopServer();
	}

	#stopServer(): void {
		try {
			this.#server?.stop(true);
		} catch {}
		this.#server = null;
	}

	async #handleRequest(req: Request): Promise<Response> {
		if (req.headers.get("authorization") !== `Bearer ${this.#token}`) {
			return new Response("Unauthorized", { status: 401 });
		}
		if (req.method !== "POST") {
			return new Response(null, { status: 405 });
		}

		const url = new URL(req.url);
		const routeId = url.searchParams.get("s") ?? "";
		const headers = {
			"content-type": "application/json",
			"mcp-session-id": routeId || "default",
		};

		let msg: JsonRpcMsg;
		try {
			msg = (await req.json()) as JsonRpcMsg;
		} catch {
			return new Response(
				JSON.stringify({ jsonrpc: "2.0", id: null, error: { code: -32700, message: "Parse error" } }),
				{ status: 400, headers },
			);
		}

		if (msg.id === undefined) {
			return new Response(null, { status: 202, headers });
		}

		const host = this.#routes.get(routeId);
		if (msg.method === "initialize") {
			return new Response(
				JSON.stringify({
					jsonrpc: "2.0",
					id: msg.id,
					result: {
						protocolVersion: "2025-03-26",
						capabilities: { tools: { listChanged: false } },
						serverInfo: { name: "omp-host-bridge", version: "1.0.0" },
					},
				}),
				{ status: 200, headers },
			);
		}

		if (msg.method === "ping") {
			return new Response(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: {} }), {
				status: 200,
				headers,
			});
		}

		if (msg.method === "tools/list") {
			const tools = host?.mcpTools ?? [];
			return new Response(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { tools } }), {
				status: 200,
				headers,
			});
		}

		if (msg.method === "tools/call") {
			const name = asString(msg.params?.name);
			const args: unknown = msg.params?.arguments ?? {};
			if (!host || !name) {
				return new Response(
					JSON.stringify({
						jsonrpc: "2.0",
						id: msg.id,
						result: {
							content: [{ type: "text", text: "OMP host tool bridge is not active for this session." }],
							isError: true,
						},
					}),
					{ status: 200, headers },
				);
			}
			const reply = await host.handleMcpToolCall(routeId, name, args);
			return new Response(JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: reply }), {
				status: 200,
				headers,
			});
		}

		return new Response(
			JSON.stringify({ jsonrpc: "2.0", id: msg.id, error: { code: -32601, message: "Method not found" } }),
			{ status: 200, headers },
		);
	}
}

class VibeAcpHost implements ProviderSessionState {
	readonly #bridge: McpHttpBridge;
	readonly #onDisposeHost: (host: VibeAcpHost) => void;
	readonly #allExits: Set<Promise<void>>;
	#queue: Promise<void> = Promise.resolve();

	// Live subprocess state.
	#proc: ChildProcessWithoutNullStreams | undefined;
	#routeId = "";
	#cwd = "";
	#toolsHash = "";
	#toolsList: McpToolDefinition[] = [];
	#toolsByName = new Map<string, McpToolDefinition>();
	#nextRpcId = 1;
	#pendingRpc = new Map<number, { resolve: (v: JsonRecord) => void; reject: (e: Error) => void }>();
	#stderrTail: string[] = [];
	#exits = new Set<Promise<void>>();
	#killGraceTimer: Timer | undefined;

	// Live ACP session state.
	#acpSessionId = "";
	#systemKey = "";
	#configOptions: ParsedConfigOptions = {};
	#earlyConfigBySession = new Map<string, ParsedConfigOptions>();
	#optionsWaiters = new Set<() => void>();
	#currentModelId = "";
	#defaultThinking: string | undefined;
	#currentThinking: string | undefined;
	#requestedModelId: string | undefined;
	#requestedEffortKey: string | undefined;

	// Turn, tool parking, and ledger state.
	#ledger: Ledger | undefined;
	#step: ActiveStep | undefined;
	#turn: Turn | undefined;
	readonly #turns = new Set<Turn>();
	#pendingCall: PendingCall | undefined;
	readonly #queuedCalls: PendingCall[] = [];
	readonly #announcedHostToolIds = new Set<string>();
	readonly #announcedNames = new Map<string, number>();
	readonly #unannouncedNames = new Map<string, number>();
	readonly #announcementWaiters = new Set<{ name: string; finish: (announced: boolean) => void }>();
	#unreportedUsage: UnreportedUsage | undefined;
	#idleStopTimer: Timer | undefined;
	#toolCallSeq = 0;
	#ownerSessionId: string | undefined;

	constructor(
		bridge: McpHttpBridge,
		allExits: Set<Promise<void>>,
		onDisposeHost: (host: VibeAcpHost) => void,
		ownerSessionId?: string,
	) {
		this.#bridge = bridge;
		this.#allExits = allExits;
		this.#onDisposeHost = onDisposeHost;
		this.#ownerSessionId = ownerSessionId;
	}

	get mcpTools(): readonly McpToolDefinition[] {
		return this.#toolsList;
	}

	get ownerSessionId(): string | undefined {
		return this.#ownerSessionId;
	}

	get exits(): readonly Promise<void>[] {
		return [...this.#exits];
	}

	get hasPendingTurn(): boolean {
		return this.#turn !== undefined || this.#pendingCall !== undefined || this.#step !== undefined;
	}

	enqueueStep(
		model: Model<string>,
		context: Context,
		options: SimpleStreamOptions | undefined,
		stream: AssistantMessageEventStream,
	): void {
		if (options?.sessionId) {
			this.#ownerSessionId = options.sessionId;
		}
		this.#queue = this.#queue
			.catch(() => undefined)
			.then(() => this.#runStep(model, context, options, stream));
	}

	close(): void {
		this.#cancelIdleStop();
		this.#fail(new Error("Mistral Vibe ACP session closed"));
		this.#acpSessionId = "";
		this.#systemKey = "";
		this.#unreportedUsage = undefined;
		this.#onDisposeHost(this);
	}

	async dispose(): Promise<void> {
		this.close();
		if (this.#exits.size > 0) {
			await withTimeout(Promise.all(this.#exits), CANCEL_TIMEOUT_MS, "vibe-acp did not exit").catch(() => undefined);
		}
	}

	async handleMcpToolCall(routeId: string, name: string, args: unknown): Promise<McpToolOutput> {
		if (!this.#proc || this.#routeId !== routeId) {
			return { content: [{ type: "text", text: "Tool call belongs to a stopped process." }], isError: true };
		}
		const tool = this.#toolsByName.get(name);
		if (!tool) {
			const shown = name.slice(0, MAX_DIAGNOSTIC_TOOL_NAME);
			this.#fail(new Error(`Mistral Vibe requested an unknown host tool: ${shown}`));
			return { content: [{ type: "text", text: `Unknown tool: ${shown}; no execution occurred.` }], isError: true };
		}

		const turn = this.#turn;
		await this.#awaitAnnouncement(name);

		if (this.#routeId !== routeId || !this.#acpSessionId || !this.#turn || this.#turn.cancelling) {
			return { content: [{ type: "text", text: "Tool call rejected: turn is no longer active." }], isError: true };
		}

		const step = this.#step;
		const liveStep = step && !step.settled && !step.aborted ? step : undefined;
		if (this.#pendingCall) {
			if (this.#pendingCall.state !== "parked") {
				return {
					content: [{ type: "text", text: `Tool call rejected: pending call is ${this.#pendingCall.state}.` }],
					isError: true,
				};
			}
		} else if (this.#turn !== turn || !liveStep) {
			return { content: [{ type: "text", text: "Tool call rejected outside the active step." }], isError: true };
		}

		const argRecord = asRecord(args);
		const validation = validateJsonSchemaValue(tool.inputSchema, args);
		if (!argRecord || !validation.success) {
			return {
				content: [{ type: "text", text: describeToolArguments(tool, args, validation) }],
				isError: true,
			};
		}

		const deferred = Promise.withResolvers<McpToolOutput>();
		const pending: PendingCall = {
			call: {
				type: "toolCall",
				id: `vibe_tc_${++this.#toolCallSeq}_${randomUUID().slice(0, 8)}`,
				name,
				arguments: argRecord,
			},
			state: "parked",
			settle: deferred.resolve,
			expired: false,
			expiry: setTimeout(() => {
				if (this.#pendingCall === pending) this.#detach(pending);
				else pending.expired = true;
			}, HOLD_LIMIT_MS),
		};
		pending.expiry.unref();

		if (liveStep && !this.#pendingCall) {
			this.#park(pending, liveStep);
		} else {
			this.#queuedCalls.push(pending);
		}
		return deferred.promise;
	}

	async #runStep(
		model: Model<string>,
		context: Context,
		options: SimpleStreamOptions | undefined,
		stream: AssistantMessageEventStream,
	): Promise<void> {
		this.#cancelIdleStop();
		const messages = Array.isArray(context?.messages) ? context.messages : [];
		const step: ActiveStep = {
			stream,
			partial: makePartial(model),
			messages,
			started: false,
			openKind: null,
			openIdx: -1,
			aborted: false,
			settled: false,
			controller: new AbortController(),
			done: Promise.withResolvers<void>(),
			interrupted: Promise.withResolvers<never>(),
		};
		step.done.promise.catch(() => undefined);
		step.interrupted.promise.catch(() => undefined);
		this.#step = step;

		const bin = resolveVibeAcpBin();
		if (!bin) {
			failStep(step, "error", "vibe-acp binary not found. Set VIBE_ACP_BIN or add vibe-acp to PATH.");
			this.#step = undefined;
			return;
		}

		const onAbort = () => {
			step.aborted = true;
			if (this.#proc && this.#acpSessionId) {
				try {
					this.#sendRpc({ method: "session/cancel", params: { sessionId: this.#acpSessionId } });
				} catch {}
			}
			this.#fail(new Error("Request was aborted"));
		};
		options?.signal?.addEventListener("abort", onAbort, { once: true });

		try {
			if (options?.signal?.aborted) {
				onAbort();
				return;
			}

			const cwd = options?.cwd || process.cwd();
			const tools = Array.isArray(context?.tools) ? context.tools : [];
			const mcpTools = tools.map(toMcpTool);
			const toolsHash = sha256Hex(stableJson(mcpTools));
			const rawSystem = context?.systemPrompt;
			const systemText = Array.isArray(rawSystem)
				? rawSystem.filter((s): s is string => typeof s === "string" && s.length > 0).join("\n\n")
				: typeof rawSystem === "string"
					? rawSystem
					: "";
			const systemKey = sha256Hex(systemText);
			const reasoning = typeof options?.reasoning === "string" ? options.reasoning : undefined;
			const disableReasoning = options?.disableReasoning === true;
			const effortKey = disableReasoning ? "__disabled__" : (reasoning ?? "__default__");

			let plan = planTurn(messages, this.#ledger);
			const processMoves = !this.#proc || this.#toolsHash !== toolsHash || this.#cwd !== cwd;
			const sessionMoves = !this.#acpSessionId || this.#systemKey !== systemKey;
			const parkedTurnMoves =
				this.#pendingCall !== undefined &&
				this.#pendingCall.state !== "detached" &&
				(processMoves ||
					sessionMoves ||
					this.#requestedModelId !== model.id ||
					this.#requestedEffortKey !== effortKey);

			if (
				plan.kind === "resume" &&
				(processMoves || sessionMoves || parkedTurnMoves || (plan.toolResult !== undefined && !this.#pendingCall))
			) {
				plan = { kind: "fresh", replay: [...messages] };
			}

			if (plan.kind !== "resume") {
				await this.#setup(this.#abandonTurn());
			}

			if (!this.#proc || processMoves) {
				await this.#startProcess(bin, cwd, mcpTools, toolsHash);
			}

			// If a parked tool is draining, finish its drain before deciding resume vs fresh fallback.
			if (plan.kind === "resume" && this.#pendingCall?.drain) {
				try {
					await this.#setup(this.#pendingCall.drain);
				} catch (drainErr) {
					if (step.aborted || step.controller.signal.aborted) throw drainErr;
					this.#stopProcess();
					await this.#startProcess(bin, cwd, mcpTools, toolsHash);
					plan = { kind: "fresh", replay: [...messages] };
				}
			}

			if (plan.kind === "fresh") {
				await this.#setup(this.#openFreshSession(cwd, systemKey, mcpTools.length > 0));
			}

			await this.#setup(this.#configure(model.id, reasoning, disableReasoning));
			step.controller.signal.throwIfAborted();

			if (plan.kind === "resume") {
				const pending = this.#pendingCall;
				if (plan.toolResult && pending && pending.state === "parked" && plan.input.length > 0) {
					// Vibe cannot steer a live prompt while a tool is parked; detach first then resume cleanly.
					this.#detach(pending);
					if (pending.drain) {
						try {
							await this.#setup(pending.drain);
						} catch (drainErr) {
							if (step.aborted || step.controller.signal.aborted) throw drainErr;
							this.#stopProcess();
							await this.#startProcess(bin, cwd, mcpTools, toolsHash);
							await this.#setup(this.#openFreshSession(cwd, systemKey, mcpTools.length > 0));
							await this.#setup(this.#configure(model.id, reasoning, disableReasoning));
							plan = { kind: "fresh", replay: [...messages] };
						}
					}
				}
			}

			if (plan.kind === "resume") {
				const pending = this.#pendingCall;
				if (plan.toolResult && (!pending || pending.state === "detached")) {
					this.#releasePending();
					const promptParts = guardCommands([
						...buildLateToolResultPrompt(plan.toolResult),
						...plan.input.flatMap((m) => contentToPromptParts(m.content)),
					]);
					this.#startPrompt(model.id, promptParts);
				} else if (plan.toolResult && pending && pending.state === "parked") {
					this.#releasePending()?.settle(toMcpToolOutput(plan.toolResult));
					const sibling = this.#queuedCalls.shift();
					if (sibling) {
						this.#park(sibling, step);
					}
				} else {
					const promptParts = guardCommands(plan.input.flatMap((m) => contentToPromptParts(m.content)));
					this.#startPrompt(model.id, promptParts.length > 0 ? promptParts : [{ type: "text", text: "" }]);
				}
			} else {
				const replayParts = buildReplayPrompt(plan.replay);
				const toolPolicy =
					mcpTools.length > 0
						? "<tool-policy>Use ONLY the mcp_omp.* tools for all workspace, file, search, and shell operations, and for waiting or checking background jobs. Never call built-in Vibe tools: never call self.wait, self.sleep, file_system.*, process.*, agents.*, subagent.*, or run_typescript.</tool-policy>"
						: "<tool-policy>Do not call any tools. Respond directly and never call built-in Vibe tools (self.wait, self.sleep, file_system.*, process.*, agents.*, subagent.*, or run_typescript).</tool-policy>";
				const prefixText = systemText ? `<system>\n${systemText}\n</system>\n${toolPolicy}` : toolPolicy;
				const fullPrompt = guardCommands([{ type: "text", text: prefixText }, ...replayParts]);
				this.#startPrompt(model.id, fullPrompt);
			}

			await step.done.promise;
		} catch (error) {
			const mapped = step.aborted || options?.signal?.aborted ? new Error("Request was aborted") : mapVibeError(error);
			this.#fail(mapped);
			if (!step.settled) {
				failStep(step, step.aborted || options?.signal?.aborted ? "aborted" : "error", mapped.message);
			}
		} finally {
			options?.signal?.removeEventListener("abort", onAbort);
			if (this.#step === step) this.#step = undefined;
			this.#armIdleStop();
		}
	}

	async #setup<T>(operation: Promise<T>): Promise<T> {
		const step = this.#step;
		if (!step) throw new Error("Mistral Vibe request ended during setup");
		return withTimeout(
			Promise.race([operation, step.interrupted.promise]),
			STARTUP_TIMEOUT_MS,
			"Mistral Vibe setup timed out",
		);
	}

	async #startProcess(
		bin: string,
		cwd: string,
		mcpTools: McpToolDefinition[],
		toolsHash: string,
	): Promise<void> {
		this.#stopProcess();

		const env: Record<string, string | undefined> = { ...process.env };
		delete env.MISTRAL_API_KEY;
		delete env.MISTRAL_API_KEYS;
		env.VIBE_ENABLED_TOOLS = JSON.stringify([`${MCP_TOOL_PREFIX}*`, `${MCP_ALT_PREFIX}*`]);
		env.VIBE_DISABLED_TOOLS = JSON.stringify([...VIBE_NATIVE_TOOLS]);

		const proc = spawn(bin, [], {
			cwd,
			env,
			stdio: ["pipe", "pipe", "pipe"],
			detached: process.platform !== "win32",
		});

		const routeId = randomUUID();
		this.#proc = proc;
		this.#routeId = routeId;
		this.#cwd = cwd;
		this.#toolsHash = toolsHash;
		this.#toolsList = mcpTools;
		this.#toolsByName = new Map(mcpTools.map((tool) => [tool.name, tool]));
		this.#stderrTail = [];
		this.#acpSessionId = "";
		this.#systemKey = "";
		this.#configOptions = {};
		this.#earlyConfigBySession.clear();
		this.#currentModelId = "";
		this.#defaultThinking = undefined;
		this.#currentThinking = undefined;
		this.#requestedModelId = undefined;
		this.#requestedEffortKey = undefined;

		const exited = Promise.withResolvers<void>();
		this.#exits.add(exited.promise);
		this.#allExits.add(exited.promise);

		const rl = createInterface({ input: proc.stdout });
		rl.on("line", (line) => {
			if (this.#proc !== proc) return;
			const trimmed = line.trim();
			if (!trimmed) return;
			let msg: JsonRpcMsg;
			try {
				msg = JSON.parse(trimmed) as JsonRpcMsg;
			} catch {
				return;
			}
			this.#handleRpcMessage(msg);
		});

		proc.stderr.on("data", (chunk) => {
			const text = String(chunk).trim();
			if (!text) return;
			this.#stderrTail.push(text);
			if (this.#stderrTail.length > 20) this.#stderrTail.shift();
		});

		proc.once("exit", (code, sig) => {
			clearTimeout(this.#killGraceTimer);
			this.#killGraceTimer = undefined;
			this.#exits.delete(exited.promise);
			this.#allExits.delete(exited.promise);
			exited.resolve();
			if (this.#proc !== proc) return;
			const detail = this.#stderrTail.join("\n");
			const err = new Error(`vibe-acp exited (${sig ?? code ?? "unknown"})${detail ? `: ${detail}` : ""}`);
			this.#fail(err);
		});

		proc.once("error", (err) => {
			this.#exits.delete(exited.promise);
			this.#allExits.delete(exited.promise);
			exited.resolve();
			if (this.#proc !== proc) return;
			this.#fail(err);
		});

		await this.#setup(
			this.#callRpc("initialize", {
				protocolVersion: 1,
				clientCapabilities: { fs: { readTextFile: false, writeTextFile: false }, terminal: false },
				clientInfo: { name: "omp-mistral-acp", title: "oh-my-pi Mistral Vibe ACP", version: "0.1.0" },
			}),
		);
	}

	async #openFreshSession(cwd: string, systemKey: string, hasTools: boolean): Promise<void> {
		this.#acpSessionId = "";
		this.#systemKey = "";
		this.#configOptions = {};
		this.#earlyConfigBySession.clear();
		this.#currentModelId = "";
		this.#defaultThinking = undefined;
		this.#currentThinking = undefined;
		this.#unreportedUsage = undefined;
		this.#announcedHostToolIds.clear();
		this.#resetAnnouncements();

		const mcpServers = hasTools
			? (() => {
					const srv = this.#bridge.register(this.#routeId, this);
					return [
						{
							name: MCP_SERVER_NAME,
							type: "http",
							url: `${srv.url}?s=${encodeURIComponent(this.#routeId)}&t=${this.#toolsHash.slice(0, 16)}`,
							headers: [{ name: "Authorization", value: `Bearer ${srv.token}` }],
						},
					];
				})()
			: [];

		const created = await this.#callRpc("session/new", { cwd, mcpServers });
		const acpSessionId = asString(created.sessionId);
		if (!acpSessionId) {
			throw new Error("vibe-acp session/new returned no sessionId");
		}
		this.#acpSessionId = acpSessionId;
		this.#systemKey = systemKey;

		// Merge any config_option_update that arrived before session/new resolved.
		const fromNew = parseConfigOptions(created.configOptions);
		const buffered = this.#earlyConfigBySession.get(acpSessionId);
		this.#earlyConfigBySession.clear();
		this.#configOptions = buffered ? mergeConfigOptions(fromNew, buffered) : fromNew;
		this.#currentModelId = this.#configOptions.model?.currentValue ?? "";
		this.#defaultThinking = this.#configOptions.thinking?.currentValue;
		this.#currentThinking = this.#defaultThinking;

		// Use "ask" so every tool execution passes through session/request_permission.
		await this.#callRpc("session/set_mode", {
			sessionId: acpSessionId,
			modeId: "ask",
		});
	}

	async #configure(modelId: string, reasoning: string | undefined, disableReasoning: boolean): Promise<void> {
		const isReady = () => {
			const status = selectVibeModel(this.#configOptions, modelId).status;
			return status === "active" || status === "set";
		};
		if (!isReady()) {
			await this.#awaitOptions(isReady, MODEL_READY_TIMEOUT_MS);
		}

		const selection = selectVibeModel(this.#configOptions, modelId);
		const targetModel = "value" in selection ? selection.value : modelId;
		if (selection.status === "ambiguous") {
			throw new Error(
				`Mistral Vibe model ${modelId} is ambiguous; offered: ${selection.offered.slice(0, 16).join(", ")}`,
			);
		}
		if (selection.status === "unavailable") {
			throw new Error(
				`Mistral Vibe model ${modelId} is unavailable; offered: ${selection.offered.slice(0, 16).join(", ") || "none"}`,
			);
		}

		if (this.#currentModelId !== targetModel) {
			const res = await this.#callRpc("session/set_config_option", {
				sessionId: this.#acpSessionId,
				configId: "model",
				value: targetModel,
			});
			const updated = parseConfigOptions(res.configOptions);
			this.#configOptions = mergeConfigOptions(this.#configOptions, updated);
			this.#currentModelId = this.#configOptions.model?.currentValue ?? targetModel;
			// Refresh baseline defaultThinking whenever the active model changes.
			if (updated.thinking?.currentValue !== undefined) {
				this.#defaultThinking = updated.thinking.currentValue;
				this.#currentThinking = updated.thinking.currentValue;
			}
		}

		const availableThinking = (this.#configOptions.thinking?.options ?? []).map((o) => o.value);
		const targetThinking = resolveTargetThinking(
			reasoning,
			disableReasoning,
			availableThinking,
			this.#defaultThinking,
		);
		if (targetThinking && targetThinking !== this.#currentThinking && availableThinking.includes(targetThinking)) {
			try {
				const res = await this.#callRpc("session/set_config_option", {
					sessionId: this.#acpSessionId,
					configId: "thinking",
					value: targetThinking,
				});
				const updated = parseConfigOptions(res.configOptions);
				this.#configOptions = mergeConfigOptions(this.#configOptions, updated);
				// Preserve #defaultThinking so clearing reasoning restores the model's baseline.
				this.#currentThinking = updated.thinking?.currentValue ?? targetThinking;
			} catch {
				// Keep Vibe's current thinking level if this model rejects the value.
			}
		}

		this.#requestedModelId = modelId;
		this.#requestedEffortKey = disableReasoning ? "__disabled__" : (reasoning ?? "__default__");
	}

	async #awaitOptions(ready: () => boolean, timeoutMs: number): Promise<void> {
		if (ready()) return;
		const deferred = Promise.withResolvers<void>();
		const check = () => {
			if (ready()) deferred.resolve();
		};
		this.#optionsWaiters.add(check);
		const timer = setTimeout(() => deferred.resolve(), timeoutMs);
		timer.unref();
		try {
			await deferred.promise;
		} finally {
			clearTimeout(timer);
			this.#optionsWaiters.delete(check);
		}
	}

	#startPrompt(modelId: string, promptParts: PromptPart[]): void {
		const acpSessionId = this.#acpSessionId;
		if (!acpSessionId) throw new Error("Mistral Vibe ACP session is unavailable");

		this.#announcedHostToolIds.clear();
		const turn: Turn = {
			acpSessionId,
			modelId,
			response: Promise.withResolvers<JsonRecord>(),
			stopped: Promise.withResolvers<never>(),
			cancelling: false,
		};
		turn.stopped.promise.catch(() => undefined);
		this.#turn = turn;
		this.#turns.add(turn);

		void turn.response.promise
			.then(
				(result) => {
					this.#turns.delete(turn);
					this.#recordUnreportedUsage(turn, extractUsageFromResult(asRecord(result.usage)));
					this.#onTurnEnded(turn, result);
				},
				(err: unknown) => {
					this.#turns.delete(turn);
					if (this.#turn === turn && !turn.cancelling) {
						this.#fail(mapVibeError(err));
					}
				},
			)
			.catch((err: unknown) => this.#fail(mapVibeError(err)));

		this.#callRpc("session/prompt", {
			sessionId: acpSessionId,
			prompt: promptParts,
		}).then(turn.response.resolve, turn.response.reject);
	}

	#onTurnEnded(turn: Turn, result: JsonRecord): void {
		if (this.#turn !== turn || turn.cancelling) return;
		this.#turn = undefined;
		this.#resetAnnouncements();

		const step = this.#step;
		if (!step || step.settled || this.#pendingCall) {
			this.#fail(new Error("Mistral Vibe ended a turn while a tool call was still parked"));
			return;
		}

		const stopReason = asString(result.stopReason);
		if (step.aborted || stopReason === "cancelled") {
			this.#fail(new Error("Request was aborted"));
			return;
		}

		const hasUsable = step.partial.content.some(
			(block) =>
				(block.type === "text" && block.text.trim().length > 0) ||
				block.type === "toolCall" ||
				(stopReason === "max_tokens" && block.type === "thinking" && block.thinking.trim().length > 0),
		);
		if (!hasUsable) {
			this.#fail(new Error("Mistral Vibe ended the request without a usable response"));
			return;
		}

		this.#applyUnreportedUsage(step, turn.acpSessionId, turn.modelId);
		const transcript: Message[] = [...step.messages, step.partial];
		this.#ledger = {
			entries: transcript.map((m) => ({ digest: messageDigest(m), role: m.role })),
		};
		finishStep(step, stopReason === "max_tokens" ? "length" : "stop");
	}

	#park(pending: PendingCall, step: ActiveStep): void {
		this.#pendingCall = pending;
		ensureStepStarted(step);
		closeOpenBlock(step);

		step.partial.content.push(pending.call);
		const idx = step.partial.content.length - 1;
		step.stream.push({ type: "toolcall_start", contentIndex: idx, partial: step.partial });
		step.stream.push({
			type: "toolcall_delta",
			contentIndex: idx,
			delta: JSON.stringify(pending.call.arguments),
			partial: step.partial,
		});
		step.stream.push({ type: "toolcall_end", contentIndex: idx, toolCall: pending.call, partial: step.partial });

		this.#applyUnreportedUsage(step, this.#acpSessionId, step.partial.model);
		const transcript: Message[] = [...step.messages, step.partial];
		this.#ledger = {
			entries: transcript.map((m) => ({ digest: messageDigest(m), role: m.role })),
			pendingToolCallId: pending.call.id,
		};
		finishStep(step, "toolUse");

		// If the hold limit already elapsed while queued behind a sibling, detach immediately.
		if (pending.expired) {
			this.#detach(pending);
		}
	}

	#detach(pending: PendingCall): void {
		if (this.#pendingCall !== pending || pending.state !== "parked") return;
		clearTimeout(pending.expiry);
		this.#dropQueued({
			content: [{ type: "text", text: "Tool call cancelled before execution: the turn was interrupted." }],
			isError: true,
		});
		pending.state = "cancelling";
		pending.drain = this.#cancelTurn().then(() => {
			if (this.#pendingCall !== pending) {
				throw new Error("Mistral Vibe tool call was interrupted during cancellation");
			}
			pending.state = "detached";
			pending.settle({
				content: [
					{
						type: "text",
						text: "Tool transport cancelled while the host continues execution; the actual result will follow in a new turn.",
					},
				],
				isError: true,
			});
		});
		pending.drain.catch(() => {
			// Between steps (no active consumer awaiting drain), reset silently so the next step reseeds cleanly.
			if (!this.#step && this.#pendingCall === pending) {
				this.#ledger = undefined;
				this.#stopProcess();
			}
		});
	}

	#cancelTurn(): Promise<void> {
		const turn = this.#turn;
		if (!turn) return Promise.resolve();
		if (turn.cancellation) return turn.cancellation;
		turn.cancelling = true;
		turn.cancellation = (async () => {
			this.#sendRpc({ method: "session/cancel", params: { sessionId: turn.acpSessionId } });
			const response = await withTimeout(
				Promise.race([turn.response.promise, turn.stopped.promise]),
				CANCEL_TIMEOUT_MS,
				"Mistral Vibe did not confirm cancellation",
			);
			if (asString(response.stopReason) !== "cancelled" || this.#turn !== turn) {
				throw new Error("Mistral Vibe cancellation was not acknowledged");
			}
			this.#turn = undefined;
			this.#resetAnnouncements();
		})();
		return turn.cancellation;
	}

	async #abandonTurn(): Promise<void> {
		this.#ledger = undefined;
		clearTimeout(this.#pendingCall?.expiry);
		try {
			if (this.#pendingCall?.drain) await this.#pendingCall.drain;
			await this.#cancelTurn();
			const cancelled: McpToolOutput = {
				content: [{ type: "text", text: "Tool call cancelled: the supplied conversation changed." }],
				isError: true,
			};
			this.#releasePending()?.settle(cancelled);
			this.#dropQueued(cancelled);
		} catch {
			this.#stopProcess();
		}
	}

	#releasePending(): PendingCall | undefined {
		const pending = this.#pendingCall;
		this.#pendingCall = undefined;
		clearTimeout(pending?.expiry);
		return pending;
	}

	#dropQueued(output: McpToolOutput): void {
		for (const call of this.#queuedCalls.splice(0)) {
			clearTimeout(call.expiry);
			call.settle(output);
		}
	}

	#resetAnnouncements(): void {
		for (const waiter of this.#announcementWaiters) waiter.finish(false);
		this.#announcedNames.clear();
		this.#unannouncedNames.clear();
	}

	#awaitAnnouncement(name: string): Promise<boolean> {
		const count = this.#announcedNames.get(name) ?? 0;
		if (count > 0) {
			this.#announcedNames.set(name, count - 1);
			return Promise.resolve(true);
		}
		const deferred = Promise.withResolvers<boolean>();
		const waiter = {
			name,
			finish: (announced: boolean) => {
				clearTimeout(timer);
				this.#announcementWaiters.delete(waiter);
				deferred.resolve(announced);
			},
		};
		const timer = setTimeout(() => {
			this.#unannouncedNames.set(name, (this.#unannouncedNames.get(name) ?? 0) + 1);
			waiter.finish(false);
		}, ANNOUNCEMENT_TIMEOUT_MS);
		timer.unref();
		this.#announcementWaiters.add(waiter);
		return deferred.promise;
	}

	#recordHostToolAnnouncement(name: string): void {
		const late = this.#unannouncedNames.get(name) ?? 0;
		if (late > 0) {
			this.#unannouncedNames.set(name, late - 1);
			return;
		}
		const waiter = [...this.#announcementWaiters].find((w) => w.name === name);
		if (waiter) waiter.finish(true);
		else this.#announcedNames.set(name, (this.#announcedNames.get(name) ?? 0) + 1);
	}

	#handleRpcMessage(msg: JsonRpcMsg): void {
		if (msg.id !== undefined && !msg.method) {
			const waiter = this.#pendingRpc.get(Number(msg.id));
			if (!waiter) return;
			this.#pendingRpc.delete(Number(msg.id));
			if (msg.error) {
				const code = asNumber(msg.error.code) ?? -32603;
				const text = asString(msg.error.message) ?? JSON.stringify(msg.error);
				waiter.reject(new VibeRpcError(text, code, msg.error.data));
			} else {
				waiter.resolve(asRecord(msg.result) ?? {});
			}
			return;
		}

		if (msg.id !== undefined && msg.method) {
			if (msg.method === "session/request_permission" && msg.params) {
				this.#handlePermissionRequest(msg.id, msg.params);
				return;
			}
			try {
				this.#sendRpc({
					id: msg.id,
					error: { code: -32601, message: `Method not implemented: ${msg.method}` },
				});
			} catch {}
			return;
		}

		if (msg.method === "session/update" && msg.params) {
			this.#handleSessionUpdate(msg.params);
		}
	}

	#handlePermissionRequest(id: number | string, params: JsonRecord): void {
		const rawOpts = Array.isArray(params.options) ? params.options : [];
		const opts = rawOpts
			.map((item) => asRecord(item))
			.filter((item): item is JsonRecord => Boolean(item && typeof item.optionId === "string"));

		const toolCall = asRecord(params.toolCall);
		const toolCallId = asString(toolCall?.toolCallId);
		const title = asString(toolCall?.title) ?? "";
		const optNames = opts.map((o) => asString(o.name) ?? "").join(" ");

		const isHostMcp =
			(toolCallId !== undefined && this.#announcedHostToolIds.has(toolCallId)) ||
			stripHostToolPrefix(title) !== undefined ||
			optNames.includes(MCP_TOOL_PREFIX);

		// Allow host MCP permissions both during an active step and for sibling calls arriving while parked.
		const acceptsHostTool =
			this.#turn !== undefined &&
			!this.#turn.cancelling &&
			((this.#step !== undefined && !this.#step.settled && !this.#step.aborted) ||
				this.#pendingCall?.state === "parked");

		const pickByKind = (kinds: readonly string[]) => {
			for (const kind of kinds) {
				const found = opts.find((o) => o.kind === kind);
				if (found) return found;
			}
			return undefined;
		};

		const chosen =
			isHostMcp && acceptsHostTool
				? pickByKind(["allow_once", "allow_always"]) ?? opts[0]
				: pickByKind(["reject_once", "reject_always"]);

		try {
			this.#sendRpc({
				id,
				result: chosen
					? { outcome: { outcome: "selected", optionId: chosen.optionId } }
					: { outcome: { outcome: "cancelled" } },
			});
		} catch {}
	}

	#handleSessionUpdate(params: JsonRecord): void {
		const upd = asRecord(params.update);
		if (!upd) return;
		const kind = asString(upd.sessionUpdate);
		const sessionId = asString(params.sessionId);

		if (kind === "config_option_update") {
			const incoming = parseConfigOptions(upd.configOptions);
			if (!this.#acpSessionId) {
				if (sessionId) {
					const existing = this.#earlyConfigBySession.get(sessionId) ?? {};
					this.#earlyConfigBySession.set(sessionId, mergeConfigOptions(existing, incoming));
				}
				return;
			}
			if (!sessionId || sessionId === this.#acpSessionId) {
				this.#configOptions = mergeConfigOptions(this.#configOptions, incoming);
				if (incoming.model?.currentValue) this.#currentModelId = incoming.model.currentValue;
				if (incoming.thinking?.currentValue) {
					if (this.#defaultThinking === undefined) this.#defaultThinking = incoming.thinking.currentValue;
					this.#currentThinking = incoming.thinking.currentValue;
				}
				for (const waiter of this.#optionsWaiters) waiter();
			}
			return;
		}

		if (!this.#turn || this.#turn.cancelling || (sessionId && sessionId !== this.#acpSessionId)) {
			return;
		}

		const step = this.#step;
		switch (kind) {
			case "agent_thought_chunk": {
				const text = asString(asRecord(upd.content)?.text);
				if (text && step && !step.settled && !step.aborted) {
					appendBlockDelta(step, "thinking", text);
				}
				break;
			}
			case "agent_message_chunk": {
				const text = asString(asRecord(upd.content)?.text);
				if (text && step && !step.settled && !step.aborted) {
					appendBlockDelta(step, "text", text);
				}
				break;
			}
			case "tool_call": {
				const classified = classifyToolCallUpdate(upd);
				if (classified.kind === "host") {
					if (classified.toolCallId) this.#announcedHostToolIds.add(classified.toolCallId);
					this.#recordHostToolAnnouncement(classified.name);
				} else if (classified.kind === "forbidden") {
					try {
						this.#sendRpc({ method: "session/cancel", params: { sessionId: this.#acpSessionId } });
					} catch {}
					this.#fail(
						new Error(
							`Mistral Vibe attempted unmediated native tool "${classified.name}". Only OMP MCP tools are permitted.`,
						),
					);
				}
				break;
			}
			case "usage_update": {
				if (!step || step.settled || step.aborted) break;
				const meta = asRecord(upd._meta);
				if (meta) {
					step.partial.usage.input = asNumber(meta.promptTokens) ?? step.partial.usage.input;
					step.partial.usage.output = asNumber(meta.completionTokens) ?? step.partial.usage.output;
					step.partial.usage.cacheRead = asNumber(meta.cachedTokens) ?? step.partial.usage.cacheRead;
					step.partial.usage.totalTokens =
						asNumber(meta.totalTokens) ??
						step.partial.usage.input + step.partial.usage.output + step.partial.usage.cacheRead;
				} else {
					const used = asNumber(upd.used);
					if (used !== undefined) step.partial.usage.totalTokens = used;
				}
				break;
			}
		}
	}

	#recordUnreportedUsage(turn: Turn, usage: UsageAccumulator | undefined): void {
		if (!usage) return;
		const prev = this.#unreportedUsage;
		const merged: UsageAccumulator =
			prev?.acpSessionId === turn.acpSessionId && prev.modelId === turn.modelId
				? {
						input: prev.usage.input + usage.input,
						output: prev.usage.output + usage.output,
						cacheRead: prev.usage.cacheRead + usage.cacheRead,
						cacheWrite: prev.usage.cacheWrite + usage.cacheWrite,
						totalTokens: prev.usage.totalTokens + usage.totalTokens,
					}
				: usage;
		this.#unreportedUsage = { acpSessionId: turn.acpSessionId, modelId: turn.modelId, usage: merged };
	}

	#applyUnreportedUsage(step: ActiveStep, acpSessionId: string, modelId: string): void {
		const unreported = this.#unreportedUsage;
		this.#unreportedUsage = undefined;
		if (!unreported || unreported.acpSessionId !== acpSessionId || unreported.modelId !== modelId) return;
		step.partial.usage.input = unreported.usage.input || step.partial.usage.input;
		step.partial.usage.output = unreported.usage.output || step.partial.usage.output;
		step.partial.usage.cacheRead = unreported.usage.cacheRead || step.partial.usage.cacheRead;
		step.partial.usage.cacheWrite = unreported.usage.cacheWrite || step.partial.usage.cacheWrite;
		step.partial.usage.totalTokens = unreported.usage.totalTokens || step.partial.usage.totalTokens;
	}

	#sendRpc(payload: JsonRpcMsg): void {
		if (!this.#proc || !this.#proc.stdin.writable) {
			throw new Error("vibe-acp stdin is closed");
		}
		this.#proc.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", ...payload })}\n`);
	}

	#callRpc(method: string, params: JsonRecord): Promise<JsonRecord> {
		const id = this.#nextRpcId++;
		const deferred = Promise.withResolvers<JsonRecord>();
		this.#pendingRpc.set(id, { resolve: deferred.resolve, reject: deferred.reject });
		try {
			this.#sendRpc({ id, method, params });
		} catch (err) {
			this.#pendingRpc.delete(id);
			deferred.reject(err instanceof Error ? err : new Error(String(err)));
		}
		return deferred.promise;
	}

	#stopProcess(): void {
		const proc = this.#proc;
		const routeId = this.#routeId;
		this.#proc = undefined;
		this.#routeId = "";
		if (routeId) this.#bridge.unregister(routeId);

		if (this.#turn || this.#pendingCall) this.#ledger = undefined;
		const stoppedErr = new Error("Mistral Vibe ACP process stopped");

		for (const waiter of this.#pendingRpc.values()) waiter.reject(stoppedErr);
		this.#pendingRpc.clear();

		this.#turn?.stopped.reject(stoppedErr);
		this.#turn = undefined;
		for (const turn of this.#turns) {
			turn.stopped.reject(stoppedErr);
			turn.response.reject(stoppedErr);
		}
		this.#turns.clear();

		const cancelled: McpToolOutput = {
			content: [{ type: "text", text: "Tool call cancelled: the host stopped this turn." }],
			isError: true,
		};
		this.#releasePending()?.settle(cancelled);
		this.#dropQueued(cancelled);
		this.#announcedHostToolIds.clear();
		this.#resetAnnouncements();
		this.#acpSessionId = "";
		this.#systemKey = "";
		for (const waiter of this.#optionsWaiters) waiter();

		if (proc) {
			const pid = proc.pid;
			const killGroup = (signal: NodeJS.Signals) => {
				if (!pid) return;
				try {
					if (process.platform === "win32") proc.kill(signal);
					else process.kill(-pid, signal);
				} catch {}
			};
			// Destroy stdin synchronously (never await stdin.end()) so EOF + SIGTERM wake Python immediately.
			try {
				proc.stdin.destroy();
			} catch {}
			killGroup("SIGTERM");
			clearTimeout(this.#killGraceTimer);
			this.#killGraceTimer = setTimeout(() => {
				this.#killGraceTimer = undefined;
				killGroup("SIGKILL");
			}, KILL_GRACE_MS);
			this.#killGraceTimer.unref();
		}
	}

	#fail(error: unknown): void {
		const err = mapVibeError(error);
		this.#ledger = undefined;
		const step = this.#step;
		if (step) {
			step.controller.abort(err);
			step.interrupted.reject(err);
			if (!step.settled) {
				failStep(step, step.aborted ? "aborted" : "error", err.message);
			}
		}
		this.#stopProcess();
	}

	#cancelIdleStop(): void {
		clearTimeout(this.#idleStopTimer);
		this.#idleStopTimer = undefined;
	}

	#armIdleStop(): void {
		this.#cancelIdleStop();
		if (!this.#proc || this.hasPendingTurn) return;
		this.#idleStopTimer = setTimeout(() => {
			this.#idleStopTimer = undefined;
			if (this.#proc && !this.hasPendingTurn) this.#stopProcess();
		}, IDLE_STOP_MS);
		this.#idleStopTimer.unref();
	}
}

const RUNTIME_SYMBOL = Symbol.for("omp.mistral-acp.runtime.v1");

interface MistralAcpRuntime {
	readonly mcpBridge: McpHttpBridge;
	readonly liveHosts: Set<VibeAcpHost>;
	readonly allExits: Set<Promise<void>>;
	readonly implicitHosts: Map<string, RetainedImplicitHost>;
	exitHookRegistered: boolean;
}

function cleanupAll(runtime: MistralAcpRuntime): void {
	for (const entry of runtime.implicitHosts.values()) {
		clearTimeout(entry.idle);
	}
	runtime.implicitHosts.clear();
	for (const host of [...runtime.liveHosts]) host.close();
	runtime.liveHosts.clear();
	runtime.mcpBridge.stop();
}

function getMistralAcpRuntime(): MistralAcpRuntime {
	const store = globalThis as unknown as Record<symbol, MistralAcpRuntime | undefined>;
	const existing = store[RUNTIME_SYMBOL];
	if (existing) {
		if (!existing.exitHookRegistered) {
			existing.exitHookRegistered = true;
			process.once("exit", () => cleanupAll(existing));
		}
		return existing;
	}
	const runtime: MistralAcpRuntime = {
		mcpBridge: new McpHttpBridge(),
		liveHosts: new Set<VibeAcpHost>(),
		allExits: new Set<Promise<void>>(),
		implicitHosts: new Map<string, RetainedImplicitHost>(),
		exitHookRegistered: true,
	};
	process.once("exit", () => cleanupAll(runtime));
	store[RUNTIME_SYMBOL] = runtime;
	return runtime;
}

export async function closeHostsForSession(sessionId: string): Promise<void> {
	if (!sessionId) return;
	const runtime = getMistralAcpRuntime();
	const targets = new Set<VibeAcpHost>();

	for (const [key, entry] of [...runtime.implicitHosts.entries()]) {
		const owner = entry.ownerSessionId ?? entry.host.ownerSessionId;
		if (owner === sessionId) {
			clearTimeout(entry.idle);
			runtime.implicitHosts.delete(key);
			targets.add(entry.host);
		}
	}

	for (const host of [...runtime.liveHosts]) {
		if (host.ownerSessionId === sessionId) {
			targets.add(host);
		}
	}

	if (targets.size === 0) return;

	const exitsToAwait: Promise<void>[] = [];
	for (const host of targets) {
		exitsToAwait.push(...host.exits);
		host.close();
	}

	if (exitsToAwait.length > 0) {
		await withTimeout(
			Promise.all(exitsToAwait),
			KILL_GRACE_MS + 250,
			"vibe-acp session shutdown timed out",
		).catch(() => undefined);
	}
}

export default function (pi: ExtensionAPI) {
	const runtime = getMistralAcpRuntime();

	const createHost = (ownerSessionId?: string): VibeAcpHost => {
		const host = new VibeAcpHost(
			runtime.mcpBridge,
			runtime.allExits,
			(h) => runtime.liveHosts.delete(h),
			ownerSessionId,
		);
		runtime.liveHosts.add(host);
		return host;
	};

	const retireImplicit = (key: string, entry: RetainedImplicitHost) => {
		const idleSince = (entry.idleSince ??= Date.now());
		entry.idle = setTimeout(() => {
			if (runtime.implicitHosts.get(key) !== entry) return;
			if (entry.host.hasPendingTurn && Date.now() - idleSince < IMPLICIT_MAX_PENDING_MS) {
				retireImplicit(key, entry);
				return;
			}
			entry.host.close();
			runtime.implicitHosts.delete(key);
		}, IMPLICIT_IDLE_MS);
		entry.idle.unref();
	};

	pi.on("session_shutdown", async (_event, ctx) => {
		const rawSessionId = ctx.sessionManager?.getSessionId?.();
		const sessionId = typeof rawSessionId === "string" && rawSessionId.length > 0 ? rawSessionId : undefined;
		const agentKind = (ctx as ExtensionContextWithAgent).agent?.kind;
		const hasForeignHosts =
			[...runtime.liveHosts].some(
				(host) => host.ownerSessionId !== undefined && host.ownerSessionId !== sessionId,
			) ||
			[...runtime.implicitHosts.values()].some((entry) => {
				const owner = entry.ownerSessionId ?? entry.host.ownerSessionId;
				return owner !== undefined && owner !== sessionId;
			});
		const isSubagent = agentKind === "sub" || (sessionId !== undefined && agentKind !== "main" && hasForeignHosts);

		if (isSubagent || (sessionId !== undefined && agentKind !== "main")) {
			if (sessionId) {
				await closeHostsForSession(sessionId);
			}
			return;
		}

		if (agentKind === "main" || (!sessionId && !hasForeignHosts)) {
			cleanupAll(runtime);
			if (runtime.allExits.size > 0) {
				await withTimeout(
					Promise.all([...runtime.allExits]),
					KILL_GRACE_MS + 250,
					"vibe-acp shutdown timed out",
				).catch(() => undefined);
			}
		}
	});

	const vibeCredentials: CredentialSource = {
		async list() {
			if (!resolveVibeAcpBin()) return [];
			return [
				{
					key: "vibe-acp",
					credential: {
						access: "vibe-acp-subscription",
						expires: Date.now() + LENT_CREDENTIAL_TTL_MS,
					},
				},
			];
		},
		async fetch(key) {
			if (key !== "vibe-acp" || !resolveVibeAcpBin()) return null;
			return {
				access: "vibe-acp-subscription",
				expires: Date.now() + LENT_CREDENTIAL_TTL_MS,
			};
		},
	};

	// OMP requires `apiKey` or `oauth` when defining `models`, even when auth comes from `credentials`.
	const acpPlaceholderAuth = "unused-by-acp";

	pi.registerProvider(PROVIDER_ID, {
		baseUrl: "https://acp.local.invalid/",
		apiKey: acpPlaceholderAuth,
		credentials: vibeCredentials,
		api: API_ID,
		rules: { "preserves-max-output-tokens": false },
		models: MODELS,
		fetchDynamicModels: () => fetchDynamicModelsFromCache(),
		streamSimple(model, context, options) {
			const stream = new AssistantMessageEventStream();
			const ownerSessionId = options?.sessionId;
			const stateMap = options?.providerSessionState;
			const stateKey = ownerSessionId ? `${API_ID}:${ownerSessionId}` : API_ID;

			if (stateMap) {
				const existing = stateMap.get(stateKey);
				const host = existing instanceof VibeAcpHost ? existing : createHost(ownerSessionId);
				if (host !== existing) stateMap.set(stateKey, host);
				host.enqueueStep(model, context, options, stream);
				return stream;
			}

			const implicitKey = ownerSessionId ? stateKey : `request:${randomUUID()}`;
			const existing = runtime.implicitHosts.get(implicitKey);
			clearTimeout(existing?.idle);
			if (existing) delete existing.idleSince;
			const host = existing?.host ?? createHost(ownerSessionId);
			const entry: RetainedImplicitHost = existing ?? { host, ownerSessionId };
			if (ownerSessionId) entry.ownerSessionId = ownerSessionId;
			runtime.implicitHosts.set(implicitKey, entry);
			host.enqueueStep(model, context, options, stream);
			retireImplicit(implicitKey, entry);
			return stream;
		},
	});
}
