import { Type } from "@sinclair/typebox"
import type { OpenClawPluginApi } from "openclaw/plugin-sdk"
import type { SupermemoryClient } from "../client.ts"
import type { SupermemoryConfig } from "../config.ts"
import { log } from "../logger.ts"

export function registerSearchTool(
	api: OpenClawPluginApi,
	client: SupermemoryClient,
	_cfg: SupermemoryConfig,
	toolName = "supermemory_search",
): void {
	api.registerTool(
		{
			name: toolName,
			label: "Memory Search",
			description:
				"Search through long-term memories for relevant information.",
			// containerTag is deliberately NOT a parameter. Declaring it invites the
			// answering model to choose its own retrieval scope, and models do: one
			// supplied it as "" on 189 calls (an unscoped search over every other
			// instance's memories) and invented a tag on 30 more. Both return plausible
			// text and pass every call-count and tool-success check, so the resulting
			// answers are confidently about the wrong subject with no signal anywhere.
			// The scope belongs to whoever configured the store, not to the agent
			// querying it.
			// MemoryCraft (22 Nov, equal agent limits): every agent search tool, both
			// frameworks, is default 5, max 20 (memory-mem0 memory_recall, MemOS
			// memos_search, memory-engine archival_search, Hermes's supermemory_search).
			// This one had no maximum: 11 of 5,115 E1 calls asked for more than 20.
			parameters: Type.Object({
				query: Type.String({ description: "Search query" }),
				limit: Type.Optional(
					Type.Number({
						description: "Max results (default: 5)",
						minimum: 1,
						maximum: 20,
					}),
				),
			}),
			async execute(
				_toolCallId: string,
				params: { query: string; limit?: number },
			) {
				const asked = Math.floor(Number(params.limit ?? 5))
				const limit = Number.isFinite(asked) ? Math.min(Math.max(asked, 1), 20) : 5
				log.debug(`search tool: query="${params.query}" limit=${limit}`)

				// No scope argument: the client falls back to the configured container.
				const results = await client.search(params.query, limit)

				if (results.length === 0) {
					return {
						content: [
							{ type: "text" as const, text: "No relevant memories found." },
						],
					}
				}

				const text = results
					.map((r, i) => {
						const score = r.similarity
							? ` (${(r.similarity * 100).toFixed(0)}%)`
							: ""
						return `${i + 1}. ${r.content || r.memory || ""}${score}`
					})
					.join("\n")

				return {
					content: [
						{
							type: "text" as const,
							text: `Found ${results.length} memories:\n\n${text}`,
						},
					],
					details: {
						count: results.length,
						memories: results.map((r) => ({
							id: r.id,
							content: r.content,
							similarity: r.similarity,
						})),
					},
				}
			},
		},
		{ name: toolName },
	)
}
