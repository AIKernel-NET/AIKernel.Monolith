---
name: monolith-local-inference
description: Connect to an operator-provided AIKernel Monolith preview MCP server for local text chat or E5 embeddings.
---

# Monolith local inference

Connect an MCP client to the operator's Monolith address at `/mcp` using Streamable HTTP. Send the Bearer credential issued by the operator in the `Authorization` header. Keep the credential in the client's secret settings.

After initialization, call `tools/list` to check the available operations. Call `list_models` with `{}` to get the configured model IDs. Use the exact model ID throughout a request.

- Use `chat` for a single text turn. Arguments contain `model` and a `messages` array with one message whose `role` is `user` and whose `content` is text. The deployment supplies its own system instructions.
- Use `embed_text` for search vectors. Arguments contain `model` and an `input` array of nonempty texts. The result has one 384-dimensional E5 vector per input, in input order.

Tool results contain JSON in a text content block. Read `choices[0].message.content` for chat and `data` for embeddings. If the server reports an error, retain the `X-Request-Id` response header so the operator can locate the request in the audit log.

## Operator configuration

The MCP `settings` tool reads the active model and its resource limits. The operator edits local `appsettings.json` with `aik monolith config`. See the Monolith guides for showing value origins, validating and applying changes, and rolling back. Applied settings become active after restart.
