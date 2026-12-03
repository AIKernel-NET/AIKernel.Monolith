using AIKernel.Hosting;
using System.Text.Json.Nodes;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;
using AIKernel.Monolith.Internal;
using AIKernel.Monolith.OpenAI;
using ModelContextProtocol.AspNetCore;
using ModelContextProtocol.Protocol;
using ModelContextProtocol.Server;

namespace AIKernel.Monolith.Preview;

internal static class PreviewEndpoints
{
    private static readonly InferenceJsonContext Json = InferenceJsonContext.Default;

    internal static void MapPreviewApi(this WebApplication app, bool debugChat)
    {
        app.MapGet("/health", () => Results.Json(new PreviewHealth("ok", PreviewInference.Version), Json.PreviewHealth));
        app.MapGet("/v1/models", (PreviewInference inference) => Results.Json(inference.ListModels(), Json.ModelsResponse));
        app.MapPost("/v1/chat/completions", async (ChatApiRequest body, HttpContext context, PreviewInference inference) =>
            Http(await inference.CompleteAsync(body, context.TraceIdentifier, context.User, "chat.completions", context.RequestAborted),
                Json.ChatCompletionResponse));
        app.MapPost("/v1/embeddings", async (EmbeddingApiRequest body, HttpContext context, PreviewInference inference) =>
            Http(await inference.EmbedAsync(body, context.TraceIdentifier, context.User, "embeddings", context.RequestAborted),
                Json.EmbeddingResponse));

        if (debugChat)
        {
            app.MapGet("/debug/chat", () => Results.File(typeof(PreviewEndpoints).Assembly
                .GetManifestResourceStream("AIKernel.Monolith.DebugChat.html")!, "text/html; charset=utf-8"));
        }
    }

    private static IResult Http<T>(PreviewOutcome<T> outcome, JsonTypeInfo<T> type) where T : class =>
        outcome.Error is { } error
            ? Results.Json(new OpenAIErrorResponse(error), Json.OpenAIErrorResponse, statusCode: outcome.Status)
            : Results.Json(outcome.Value!, type);

    internal static void AddPreviewMcp(this IServiceCollection services, DenseModelConfiguration configuration)
    {
        var model = configuration.Models.Single();
        string activeSettings = new JsonObject
        {
            ["modelId"] = model.ModelId, ["ramBytes"] = configuration.Budget.RamBytes,
            ["weightCacheBytes"] = model.WeightCacheBytes, ["runtimeReserveBytes"] = model.RuntimeReserveBytes,
            ["vramBytes"] = model.VramBytes, ["cpuThreads"] = model.CpuThreads,
            ["contextTokens"] = model.ContextTokens, ["maxOutputTokens"] = model.MaxOutputTokens,
            ["activation"] = "restart"
        }.ToJsonString();
        services.AddMcpServer()
            .WithHttpTransport(transport => transport.SessionMode = HttpServerSessionMode.Stateless)
            .WithListToolsHandler((_, _) => ValueTask.FromResult(new ListToolsResult
            {
                Tools =
                [
                    new Tool { Name = "list_models", Description = "List configured local models.", InputSchema = Schema("""
                        {"type":"object","additionalProperties":false}
                        """) },
                    new Tool { Name = "settings", Description = "Read the active local model and resource limits.", InputSchema = Schema("""
                        {"type":"object","additionalProperties":false}
                        """) },
                    new Tool { Name = "chat", Description = "Complete one user text message.", InputSchema = Schema("""
                        {"type":"object","properties":{"model":{"type":"string"},"messages":{"type":"array","minItems":1,"maxItems":1,"items":{"type":"object","properties":{"role":{"const":"user"},"content":{"type":"string"}},"required":["role","content"],"additionalProperties":false}}},"required":["model","messages"],"additionalProperties":false}
                        """) },
                    new Tool { Name = "embed_text", Description = "Compute local E5 text embeddings.", InputSchema = Schema("""
                        {"type":"object","properties":{"model":{"type":"string"},"input":{"type":"array","items":{"type":"string"},"minItems":1}},"required":["model","input"],"additionalProperties":false}
                        """) }
                ]
            }))
            .WithCallToolHandler(async (request, cancellationToken) =>
            {
                var context = request.Services!.GetRequiredService<IHttpContextAccessor>().HttpContext!;
                var inference = request.Services!.GetRequiredService<PreviewInference>();
                var arguments = JsonSerializer.SerializeToElement(request.Params?.Arguments ?? new Dictionary<string, JsonElement>(),
                    Json.DictionaryStringJsonElement);
                try
                {
                    switch (request.Params?.Name)
                    {
                        case "list_models" when !arguments.EnumerateObject().Any():
                            return Text(JsonSerializer.Serialize(inference.ListModels(), Json.ModelsResponse));
                        case "settings" when !arguments.EnumerateObject().Any():
                            return Text(activeSettings);
                        case "chat" when arguments.Deserialize(Json.ChatApiRequest) is { } chat:
                            return ToolOutcome(await inference.CompleteAsync(chat, context.TraceIdentifier, context.User,
                                "mcp.chat", cancellationToken), Json.ChatCompletionResponse);
                        case "embed_text" when arguments.Deserialize(Json.EmbeddingApiRequest) is { } embedding:
                            return ToolOutcome(await inference.EmbedAsync(embedding, context.TraceIdentifier, context.User,
                                "mcp.embed_text", cancellationToken), Json.EmbeddingResponse);
                        default:
                            return Text("Unknown tool or invalid tool arguments.", error: true);
                    }
                }
                catch (JsonException)
                {
                    return Text("Invalid tool arguments.", error: true);
                }
            });
    }

    private static JsonElement Schema(string text)
    {
        using var document = JsonDocument.Parse(text);
        return document.RootElement.Clone();
    }

    private static CallToolResult ToolOutcome<T>(PreviewOutcome<T> result, JsonTypeInfo<T> type) where T : class =>
        result.Error is { } error
            ? Text(JsonSerializer.Serialize(new OpenAIErrorResponse(error), Json.OpenAIErrorResponse), error: true)
            : Text(JsonSerializer.Serialize(result.Value!, type));

    private static CallToolResult Text(string text, bool error = false) =>
        new() { Content = [new TextContentBlock { Text = text }], IsError = error };
}
