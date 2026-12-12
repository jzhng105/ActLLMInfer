# ActLLMInfer architecture review for 0.2.1

ActLLMInfer owns provider execution. Applications own tool execution and the decision to resume interrupted work. Routers can use observed token counts and the bundled catalog to select models. A catalog entry alone does not prove that a specific deployment accepts tools, images or a particular API.

## Decisions in this build

| Proposal | Drawback | Decision |
| --- | --- | --- |
| Replace chunks with a public event hierarchy | Every adapter, callback and downstream iterator would need a migration. Forcing every provider into a text or tool delta can also lose provider-specific data. | Keep `ChatGenerationChunk`. Share SSE framing and callback aggregation. Preserve OpenAI tool deltas alongside completed calls. |
| Parse each incremental tool argument | A valid JSON prefix can still belong to a longer argument. Parallel calls often omit their IDs after the first fragment. | Buffer by choice and tool index per request. Parse at the completion boundary. This costs memory proportional to unfinished arguments. Consumers must validate the result before execution. |
| Automatically switch models on any interrupted stream | Replaying output can duplicate a tool invocation. Even a failed initial attempt may be billed. | Advance the iterator inside the fallback boundary. Commit on the first delivered chunk, including a role-only delta. This gives up some fallback opportunities in exchange for predictable delivery. |
| Report one cost for every request | Cumulative counts can be double-counted. Cache writes, negotiated rates, nonstandard service tiers and failed attempts can change the bill. | Retain native counts and normalize known fields. Use the latest snapshot. Estimates use standard list rates and return `None` for incomplete counts, missing prices or cache writes. |
| Cache every client indefinitely | Client keys and instances can retain credentials. | Limit each cache to 128 recently used clients. This initial limit may cause churn with many tenants. It does not provide tenant isolation or detect credential rotation. Reset the cache after rotation. |

## Where the larger redesign needs evidence

- **Native asynchronous HTTP.** Thread-backed reads still occupy workers, and closing a stream between reads cannot interrupt an in-flight request. Before adding a second transport, measure throughput, time to first token, open connections and cancellation latency under concurrent slow streams. Require identical protocol tests on both transports.
- **OpenAI Responses.** The [OpenAI SDK](https://github.com/openai/openai-python#usage) uses this API as its primary interface. An adapter should retain item IDs, ordered output items, tool results and continuation state. Flattening those into Chat Completions messages would make some conversations impossible to resume. Introduce an explicit opt-in adapter once these round trips have fixtures.
- **Capability routing.** Price metadata is useful for discovery but models behind custom endpoints can differ. Keep deployment overrides and routing policy outside the core SDK. Preserve unknown capabilities as unknown. Avoid sending shared credentials or sensitive prompts to fallback destinations unless every destination is trusted.
- **More stream types.** Compare [Anthropic's final message accumulation](https://github.com/anthropics/anthropic-sdk-python/blob/main/src/anthropic/lib/streaming/_messages.py) and [LangChain's tool call chunks](https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/messages/ai.py). Revisit a public event API when a concrete integration needs lifecycle information the current chunks cannot express.

## Compatibility checks

A usage-only OpenAI event has empty `choices`. Iterate over the choices before reading a delta. The shared parser expects one JSON object per SSE data line and raises an API error on malformed JSON. Only the configured fallback list is tried. No automatic replay occurs after a chunk is delivered.

The catalog refresh removed 81 entries and added 54. Check pinned model IDs against `get_price` before relying on cost-based routing. Missing prices are unknown, never free.
