using System.Text.Json;
using AIKernel.Hosting;
using AIKernel.Monolith.Hosting;
using AIKernel.Monolith.Internal;
using AIKernel.Providers.Embedding;

namespace AIKernel.Monolith.Preview;

internal sealed record PreviewSettings
{
    public required ServerSettings Monolith { get; init; }
    public required InferenceSettings Inference { get; init; }
    public required EmbeddingSettings Embedding { get; init; }
    public RootSettings? Roots { get; init; }
    public JsonElement? ConfigurationHistory { get; init; }

    internal MountOptions BindRoots(MountOptions bootstrap)
    {
        var effective = new MountOptions(
            Roots?.ConfigRoot ?? bootstrap.ConfigRoot,
            Roots?.ModelRoot ?? bootstrap.ModelRoot,
            Roots?.VfsRoot ?? bootstrap.VfsRoot,
            Roots?.CapabilityRoot ?? bootstrap.CapabilityRoot);
        foreach (string path in new[] { effective.ConfigRoot, effective.ModelRoot, effective.VfsRoot, effective.CapabilityRoot })
            if (!Path.IsPathFullyQualified(path)) throw new InvalidDataException("Each effective root must be an absolute path.");
        var validation = effective.Validate();
        if (!validation.IsValid) throw new InvalidDataException(string.Join(Environment.NewLine, validation.Errors));
        return effective;
    }

    internal string AuditPath(MountOptions mounts)
    {
        if (Monolith.InferenceAuditFile is { } path && string.IsNullOrWhiteSpace(path))
            throw new InvalidDataException("Monolith.InferenceAuditFile must be a file path.");
        return Path.GetFullPath(Monolith.InferenceAuditFile ?? "inference-audit.jsonl", mounts.ConfigRoot);
    }


    internal static PreviewSettings Read(MountOptions mounts)
    {
        using var stream = File.OpenRead(SettingsPath(mounts));
        return Read(JsonDocument.Parse(stream, new JsonDocumentOptions { AllowDuplicateProperties = false }));
    }

    internal static string SettingsPath(MountOptions bootstrap)
    {
        if (string.IsNullOrWhiteSpace(bootstrap.ConfigRoot) || !Path.IsPathFullyQualified(bootstrap.ConfigRoot) ||
            !Directory.Exists(bootstrap.ConfigRoot))
            throw new InvalidDataException("An existing absolute --config-root is required to locate appsettings.json.");
        return Path.Combine(bootstrap.ConfigRoot, "appsettings.json");
    }

    internal static PreviewSettings Read(JsonDocument document)
    {
        using (document)
        {
            return Parse(document.RootElement);
        }
    }

    private static PreviewSettings Parse(JsonElement json)
    {
        var settings = json.Deserialize(InferenceJsonContext.Default.PreviewSettings)
            ?? throw new InvalidDataException("The Monolith settings file is empty.");
        if (settings.Monolith is null || settings.Inference is null || settings.Embedding is null)
            throw new InvalidDataException("Monolith, Inference and Embedding settings are required.");
        if (settings.Monolith.SchemaVersion != 1 || settings.Monolith.EnabledCapabilities is not { Length: 0 })
            throw new InvalidDataException("Schema version 1 with an empty EnabledCapabilities list is required by this preview.");
        if (!Uri.TryCreate(settings.Monolith.ListenUrl, UriKind.Absolute, out var url) ||
            !url.IsLoopback || url.Scheme != "http" || url.AbsolutePath != "/" ||
            url.UserInfo.Length != 0 || url.Query.Length != 0 || url.Fragment.Length != 0)
            throw new InvalidDataException("Monolith.ListenUrl must be a loopback HTTP address.");
        if (settings.Inference.ModelId == PreviewInference.E5ModelId)
            throw new InvalidDataException("Chat and E5 model IDs must be distinct.");
        if (string.IsNullOrWhiteSpace(settings.Inference.SystemPrompt))
            throw new InvalidDataException("Inference.SystemPrompt is required.");
        return settings;
    }

    internal DenseModelConfiguration BindModels(MountOptions mounts)
    {
        const long MiB = 1L << 20;
        var input = Inference;
        if (!string.Equals(Path.GetExtension(input.ModelFile), ".gguf", StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("This preview requires a registered GGUF chat model.");

        string profile = Path.GetFullPath(input.RegistrationFile, Path.GetFullPath(mounts.ConfigRoot));
        var snapshot = SnapshotBudget.Read(profile);
        long ram = input.HostResidentMiB is int host ? host * MiB : snapshot?.RamBytes ?? 1536 * MiB;
        long cache = input.RamWeightCacheMiB is int weights ? weights * MiB : snapshot?.WeightCacheBytes ?? 128 * MiB;
        long reserve = input.RuntimeReserveMiB is int workspace ? workspace * MiB : snapshot?.RuntimeReserveBytes ?? 256 * MiB;
        long vram = input.VramBudgetMiB is int gpu ? gpu * MiB : snapshot?.VramBytes ?? 0;
#if !AIKERNEL_SNAPSHOT_SOURCE
        if (snapshot is not null)
            throw new InvalidDataException("A generated snapshot requires the DenseModels SDK source build.");
#endif
        if (snapshot is not null && !string.Equals(input.ModelId, snapshot.ModelId, StringComparison.Ordinal))
            throw new InvalidDataException("Inference.ModelId must match the snapshot profile.");

        return new DenseModelConfiguration
        {
            ModelRoot = Path.GetFullPath(mounts.ModelRoot),
            SwapDirectory = Path.GetFullPath(input.SwapDirectory, Path.GetFullPath(mounts.ConfigRoot)),
            Budget = new ModelTierBudget
            {
                SsdBytes = input.SsdBudgetMiB is int storage ? storage * MiB :
                    snapshot is null ? 512 * MiB : checked(new FileInfo(Path.GetFullPath(input.ModelFile, mounts.ModelRoot)).Length + new FileInfo(profile).Length),
                RamBytes = ram,
                VramBytes = vram,
                NpuBytes = input.NpuBudgetMiB * MiB
            },
            Models = [new DenseModelSource
            {
                ModelId = input.ModelId,
                DownloadDirectory = Path.GetDirectoryName(input.ModelFile) is { Length: > 0 } path ? path : ".",
                ModelFile = Path.GetFileName(input.ModelFile),
                RegistrationFile = profile,
#if AIKERNEL_SNAPSHOT_SOURCE
                SnapshotRevision = snapshot?.Revision,
#endif
                WeightCacheBytes = cache,
                RuntimeReserveBytes = reserve,
                VramBytes = vram,
                CpuThreads = input.CpuThreads,
                ContextTokens = input.ContextTokens ?? snapshot?.ContextTokens ?? 512,
                MaxOutputTokens = input.MaxNewTokens
            }]
        };
    }

    internal LocalEmbeddingSettings BindEmbedding(MountOptions mounts)
    {
        var root = Path.GetFullPath(mounts.ModelRoot);
        var model = Path.GetFullPath(Embedding.ModelDirectory, root);
        var relative = Path.GetRelativePath(root, model);
        if (Path.IsPathRooted(relative) || relative == ".." ||
            relative.StartsWith(".." + Path.DirectorySeparatorChar, StringComparison.Ordinal))
            throw new InvalidDataException("Embedding.ModelDirectory must be within model-root.");
        return new LocalEmbeddingSettings
        {
            ModelDirectory = model,
            MaxBatchSize = Embedding.MaxBatchSize,
            MaxTokens = Embedding.MaxTokens,
            CpuThreads = Embedding.CpuThreads,
            MaxRequestBytes = 1L << 20
        };
    }
}

internal sealed class ServerSettings
{
    public string? InferenceAuditFile { get; set; }
    public int SchemaVersion { get; set; } = 1;
    public string ListenUrl { get; set; } = "http://127.0.0.1:8080";
    public bool DebugChatEnabled { get; set; }
    public string[] EnabledCapabilities { get; set; } = [];
}

internal sealed class InferenceSettings
{
    public required string ModelId { get; set; }
    public required string ModelFile { get; set; }
    public required string RegistrationFile { get; set; }
    public string SwapDirectory { get; set; } = "./swap";
    public int? SsdBudgetMiB { get; set; }
    public int? HostResidentMiB { get; set; }
    public int? RamWeightCacheMiB { get; set; }
    public int? RuntimeReserveMiB { get; set; }
    public int? VramBudgetMiB { get; set; }
    public int NpuBudgetMiB { get; set; }
    public int CpuThreads { get; set; } = 4;
    public int? ContextTokens { get; set; }
    public int MaxNewTokens { get; set; } = 16;
    public string SystemPrompt { get; set; } = "Answer briefly in the user's language.";
}

internal sealed class EmbeddingSettings
{
    public string ModelDirectory { get; set; } = "multilingual-e5-small";
    public int MaxBatchSize { get; set; } = 16;
    public int MaxTokens { get; set; } = 512;
    public int CpuThreads { get; set; } = 4;
}

internal sealed record RootSettings
{
    public string? ConfigRoot { get; init; }
    public string? ModelRoot { get; init; }
    public string? VfsRoot { get; init; }
    public string? CapabilityRoot { get; init; }
}

internal sealed record SnapshotBudget(string ModelId, string Revision, int ContextTokens,
    long RamBytes, long WeightCacheBytes, long RuntimeReserveBytes, long VramBytes, JsonElement Evidence)
{
    internal static SnapshotBudget? Read(string path)
    {
        using var stream = File.OpenRead(path);
        if (stream.Length > 16 << 20) throw new InvalidDataException("Model registration exceeds 16 MiB.");
        using var doc = JsonDocument.Parse(stream, new JsonDocumentOptions { AllowDuplicateProperties = false });
        var root = doc.RootElement;
        if (!root.TryGetProperty("format", out var format) || format.GetString() != "aikernel-paged-snapshot-v1")
            return null;
        if (!root.TryGetProperty("allocation", out var data))
            throw new InvalidDataException("The snapshot profile lacks automatic allocation. Regenerate it from the source.");
        return new(root.GetProperty("modelId").GetString()!, root.GetProperty("revision").GetString()!,
            data.GetProperty("contextTokens").GetInt32(), data.GetProperty("ramBytes").GetInt64(),
            data.GetProperty("weightCacheBytes").GetInt64(), data.GetProperty("runtimeReserveBytes").GetInt64(),
            data.GetProperty("vramBytes").GetInt64(), data.Clone());
    }
}
