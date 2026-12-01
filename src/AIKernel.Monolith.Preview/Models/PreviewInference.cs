using System.Collections.Immutable;
using System.Diagnostics;
using System.Globalization;
using System.Security.Claims;
using System.Security.Cryptography;
using AIKernel.Abstractions.Events;
using AIKernel.Abstractions.Kernel;
using AIKernel.Dtos.Context;
using AIKernel.Dtos.Events;
using AIKernel.Dtos.Execution;
using AIKernel.Dtos.Kernel;
using AIKernel.Enums;
using AIKernel.Hosting;
using AIKernel.Kernel;
using AIKernel.Kernel.Inference;
using AIKernel.Monolith.OpenAI;
using AIKernel.Providers.Embedding;

namespace AIKernel.Monolith.Preview;

internal sealed class PreviewInference(
    PreviewSettings settings,
    LocalEmbeddingProvider embedding,
    PreviewRom rom,
    IKernel kernel,
    IAuditEventWriter audit,
    ILogger<PreviewInference> logger) : IDisposable
{
    internal const string E5ModelId = "intfloat/multilingual-e5-small";
    internal const string Version = "1.0.0-preview.1";
    private readonly SemaphoreSlim execution = new(1, 1);
    private string? placementId;
    private DenseModelSession? session;

    internal ModelsResponse ListModels() => new("list",
    [
        new(settings.Inference.ModelId, "model", DenseModelHostingExtensions.GetProviderId(settings.Inference.ModelId)),
        new(E5ModelId, "model", embedding.ProviderId)
    ]);

    internal async Task RecordPlacementAsync(PlacementSelection selected, DenseModelCatalog catalog, DenseModelSession runtime,
        CancellationToken cancellationToken)
    {
        var id = Guid.CreateVersion7().ToString("N");
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["product_version"] = Version,
            ["settings_schema"] = Number(settings.Monolith.SchemaVersion),
            ["event_source"] = "AIKernel-DensePlacement",
            ["event_name"] = "Selected",
            ["backend"] = selected.Backend,
            ["requested"] = selected.Requested,
            ["capabilities"] = selected.Capabilities,
            ["reason"] = selected.Reason,
            ["ordinal"] = Number(selected.Ordinal),
            ["provider_id"] = DenseModelHostingExtensions.GetProviderId(settings.Inference.ModelId),
            ["storage_bytes"] = Number(catalog.RegisteredStorageBytes),
            ["ssd_budget_bytes"] = Number(catalog.Budget.SsdBytes),
            ["ram_budget_bytes"] = Number(catalog.Budget.RamBytes),
            ["vram_budget_bytes"] = Number(catalog.Budget.VramBytes),
            ["npu_budget_bytes"] = Number(catalog.Budget.NpuBytes)
        };
        if (runtime.WeightCacheCapacityBytes is long cache)
            metadata["weight_cache_bytes"] = Number(cache);

        await audit.LogAuditEventAsync(new AuditEvent(id, "model.placement", DateTime.UtcNow,
            settings.Inference.ModelId, "selected", AuditSeverity.Information, metadata), cancellationToken);
        session = runtime;
        placementId = id;
    }

    internal Task<PreviewOutcome<ChatCompletionResponse>> CompleteAsync(ChatApiRequest request, string requestId,
        ClaimsPrincipal caller, string operation, CancellationToken cancellationToken)
    {
        var messages = request.ReadMessages();
        var prompt = messages is [{ Role: "user", Parts.ValueKind: System.Text.Json.JsonValueKind.Undefined }]
            ? messages[0].Content : null;
        var invalid = request.Stream == true || string.IsNullOrWhiteSpace(prompt);
        return RunAsync(request.Model, settings.Inference.ModelId, requestId, caller, operation, invalid, async metadata =>
        {
            var prior = Thread.CurrentPrincipal;
            Thread.CurrentPrincipal = caller;
            try
            {
                var result = await kernel.ExecuteAsync(new KernelRequest
                {
                    Input = prompt!,
                    RootRomId = PreviewRom.Id,
                    VfsProviderId = PreviewRom.ProviderId,
                    Credentials = rom.Credentials,
                    RequestedModelId = request.Model,
                    Scope = new ContextAssemblyScope
                    {
                        Purpose = "monolith-preview",
                        Capabilities = [],
                        Metadata = ImmutableDictionary<string, string>.Empty
                    },
                    PromptOptions = new PromptGenerationOptions
                    {
                        OverflowPolicy = PromptOverflowPolicy.FailClosed,
                        IncludeSourceMetadata = false,
                        IncludeContextHash = false
                    },
                    ExecutionOptions = new ExecutionOptions
                    {
                        Temperature = 0, TopP = 1, MaxOutputTokens = settings.Inference.MaxNewTokens, StopSequences = []
                    },
                    Metadata = ImmutableDictionary<string, string>.Empty
                        .Add(KernelFacadeMetadataKeys.ProviderId, DenseModelHostingExtensions.GetProviderId(request.Model))
                }, cancellationToken);

                cancellationToken.ThrowIfCancellationRequested();
                metadata["backend"] = session!.ExecutionBackend;
                metadata["provider_id"] = DenseModelHostingExtensions.GetProviderId(request.Model);
                metadata["placement_event_id"] = placementId!;
                if (session.WeightBackingBytesRead is long reads) metadata["weight_backing_bytes_read"] = Number(reads);
                if (session.WeightCacheCapacityBytes is long cache) metadata["weight_cache_bytes"] = Number(cache);
                if (result.Status != ExecutionStatus.Succeeded || string.IsNullOrWhiteSpace(result.OutputText))
                    throw new InvalidOperationException("The registered Kernel inference failed.");

                return new ChatCompletionResponse($"cmpl-{Guid.CreateVersion7():N}", "chat.completion",
                    [new ChatChoice(0, new ChatResponseMessage("assistant", result.OutputText), "stop")]);
            }
            finally { Thread.CurrentPrincipal = prior; }
        }, cancellationToken);
    }

    internal Task<PreviewOutcome<EmbeddingResponse>> EmbedAsync(EmbeddingApiRequest request, string requestId,
        ClaimsPrincipal caller, string operation, CancellationToken cancellationToken)
    {
        var texts = request.GetTexts();
        return RunAsync(request.Model, E5ModelId, requestId, caller, operation,
            texts is null || texts.Count > settings.Embedding.MaxBatchSize, async metadata =>
        {
            var vectors = await embedding.EmbedBatchAsync(texts!, cancellationToken);
            metadata["provider_id"] = embedding.ProviderId;
            metadata["backend"] = "cpu";
            metadata["input_count"] = Number(texts!.Count);
            metadata["dimensions"] = Number(384);
            return new EmbeddingResponse("list", vectors.Select((vector, index) =>
                new EmbeddingData("embedding", index, vector)).ToArray(), E5ModelId);
        }, cancellationToken);
    }

    private async Task<PreviewOutcome<T>> RunAsync<T>(string? route, string modelId, string requestId, ClaimsPrincipal caller,
        string operation, bool invalid, Func<Dictionary<string, string>, Task<T>> execute,
        CancellationToken cancellationToken) where T : class
    {
        var start = Stopwatch.GetTimestamp();
        var metadata = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["request_id"] = requestId,
            ["operation"] = operation,
            ["caller"] = "monolith-api"
        };
        if (modelId == settings.Inference.ModelId) metadata["placement_event_id"] = placementId!;
        if (caller.Identity is not { IsAuthenticated: true })
            return await Reject(403, "policy_denied", "The request is not authorized.");
        if (!string.Equals(route, modelId, StringComparison.Ordinal))
            return await Reject(404, "model_not_found", "The requested model is unavailable for this operation.");
        if (invalid)
            return await Reject(400, "invalid_request", "Provide supported text input within the configured limits.");

        if (!await Write("inference.policy", "allowed", AuditSeverity.Information))
            return PreviewOutcome<T>.AuditUnavailable();

        try
        {
            await execution.WaitAsync(cancellationToken);
            T result;
            try { result = await execute(metadata); }
            finally { execution.Release(); }

            if (!await Write("inference.execution", "succeeded", AuditSeverity.Information))
                return PreviewOutcome<T>.AuditUnavailable();
            return new(Value: result);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            await Write("inference.execution", "canceled", AuditSeverity.Warning);
            throw;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            logger.LogWarning("Local inference failed for request {RequestId} with {FailureType}.", requestId, ex.GetType().Name);
            return await Write("inference.execution", "provider_error", AuditSeverity.Error)
                ? new(Status: 502, Error: new OpenAIError("The local provider could not complete the request.", "provider_error"))
                : PreviewOutcome<T>.AuditUnavailable();
        }

        async Task<PreviewOutcome<T>> Reject(int status, string code, string message) =>
            await Write("inference.rejected", code, AuditSeverity.Warning)
                ? new(Status: status, Error: new OpenAIError(message, code))
                : PreviewOutcome<T>.AuditUnavailable();

        async Task<bool> Write(string eventType, string outcome, AuditSeverity severity)
        {
            try
            {
                metadata["elapsed_ms"] = Number((long)Stopwatch.GetElapsedTime(start).TotalMilliseconds);
                await audit.LogAuditEventAsync(new AuditEvent(Guid.CreateVersion7().ToString("N"), eventType, DateTime.UtcNow,
                    modelId, outcome, severity, metadata));
                return true;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                logger.LogError("Inference audit could not be written for request {RequestId}.", requestId);
                return false;
            }
        }
    }

    private static string Number(long value) => value.ToString(CultureInfo.InvariantCulture);

    public void Dispose() => execution.Dispose();
}

internal sealed record PreviewOutcome<T>(T? Value = null, int Status = 200, OpenAIError? Error = null) where T : class
{
    internal static PreviewOutcome<T> AuditUnavailable() =>
        new(Status: 503, Error: new OpenAIError("Inference audit storage is unavailable.", "audit_unavailable"));
}
