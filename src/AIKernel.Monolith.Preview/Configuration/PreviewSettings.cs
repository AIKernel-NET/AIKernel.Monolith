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

    internal static PreviewSettings Read(MountOptions mounts)
    {
        using var stream = File.OpenRead(Path.Combine(mounts.ConfigRoot, "appsettings.json"));
        var settings = JsonSerializer.Deserialize(stream, InferenceJsonContext.Default.PreviewSettings)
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

        return new DenseModelConfiguration
        {
            ModelRoot = Path.GetFullPath(mounts.ModelRoot),
            SwapDirectory = Path.GetFullPath(input.SwapDirectory, Path.GetFullPath(mounts.ConfigRoot)),
            Budget = new ModelTierBudget
            {
                SsdBytes = input.SsdBudgetMiB * MiB,
                RamBytes = input.HostResidentMiB * MiB,
                VramBytes = input.VramBudgetMiB * MiB,
                NpuBytes = input.NpuBudgetMiB * MiB
            },
            Models = [new DenseModelSource
            {
                ModelId = input.ModelId,
                DownloadDirectory = Path.GetDirectoryName(input.ModelFile) is { Length: > 0 } path ? path : ".",
                ModelFile = Path.GetFileName(input.ModelFile),
                RegistrationFile = Path.GetFullPath(input.RegistrationFile, Path.GetFullPath(mounts.ConfigRoot)),
                WeightCacheBytes = input.RamWeightCacheMiB * MiB,
                RuntimeReserveBytes = input.RuntimeReserveMiB * MiB,
                VramBytes = input.VramBudgetMiB * MiB,
                CpuThreads = input.CpuThreads,
                ContextTokens = input.ContextTokens,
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
    public int SsdBudgetMiB { get; set; } = 512;
    public int HostResidentMiB { get; set; } = 1536;
    public int RamWeightCacheMiB { get; set; } = 128;
    public int RuntimeReserveMiB { get; set; } = 256;
    public int VramBudgetMiB { get; set; }
    public int NpuBudgetMiB { get; set; }
    public int CpuThreads { get; set; } = 4;
    public int ContextTokens { get; set; } = 512;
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
