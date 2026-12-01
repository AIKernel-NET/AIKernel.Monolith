using System.Text.Json;
using System.Text.Json.Serialization;
using AIKernel.Dtos.Events;
using AIKernel.Monolith.OpenAI;
using AIKernel.Monolith.Preview;

namespace AIKernel.Monolith.Internal;

[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true, UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow)]
[JsonSerializable(typeof(PreviewSettings))]
[JsonSerializable(typeof(AuditEvent))]
[JsonSerializable(typeof(OpenAIErrorResponse))]
[JsonSerializable(typeof(ModelsResponse))]
[JsonSerializable(typeof(ChatApiRequest))]
[JsonSerializable(typeof(ChatCompletionResponse))]
[JsonSerializable(typeof(EmbeddingApiRequest))]
[JsonSerializable(typeof(EmbeddingResponse))]
[JsonSerializable(typeof(Dictionary<string, JsonElement>))]
[JsonSerializable(typeof(PreviewHealth))]
internal sealed partial class InferenceJsonContext : JsonSerializerContext;

internal sealed record PreviewHealth(
    [property: JsonPropertyName("status")] string Status,
    [property: JsonPropertyName("version")] string Version);
