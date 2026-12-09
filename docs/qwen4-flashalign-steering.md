# Qwen4 serving behavior for steering requests

This build serves the selected checkpoint without runtime activation steering.
On `POST /v1/chat/completions`, clients can omit steering fields or send
`steering_mode: "off"`. The server validates both top-level fields and
the corresponding fields inside `core_parameters`.

| Request | Result |
| --- | --- |
| Explicit `off`, or zero scale with the mode omitted | Normal checkpoint generation |
| Explicit `on` or `auto`, or positive scale with the mode omitted | HTTP 400 |
| Unknown mode, non-finite or out-of-range scale, or conflicting fields | HTTP 422 |

Errors use the OpenAI JSON error envelope. A request with `stream: true`
still receives the applicable HTTP error before any event-stream headers.

For a serving regression check, compare a fresh request with one that
can reuse an ordinary checkpoint prefix. Exercise separate user and tool
turns, because some chat templates render tool results as user-shaped text.
Use synthetic prompts and compare the model's ability to answer ordinary
requests and to abstain when the supplied information is insufficient.
