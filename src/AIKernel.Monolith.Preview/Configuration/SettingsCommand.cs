using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using AIKernel.Hosting;
using AIKernel.Monolith.Hosting;

namespace AIKernel.Monolith.Preview;

internal static class SettingsCommand
{
    private const string History = "ConfigurationHistory";
    private const string Timing = "Changes take effect on restart.";
    private static readonly JsonSerializerOptions Output = new(JsonSerializerOptions.Default) { WriteIndented = true };

    internal static int Run(string[] args)
    {
        try
        {
            var bootstrap = MountOptions.From(args, Environment.GetEnvironmentVariables());
            var words = args.Where(arg => !arg.StartsWith("--", StringComparison.Ordinal)).ToArray();
            string command = words.FirstOrDefault() ?? "show";
            string file = PreviewSettings.SettingsPath(bootstrap);
            if (new FileInfo(file).LinkTarget is not null)
                throw new InvalidDataException("Open a physical appsettings.json to edit its settings.");
            using var guard = new Mutex(false, "AIKernel.Settings." +
                Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(Path.GetFullPath(file).ToUpperInvariant()))));
            bool entered;
            try { entered = guard.WaitOne(TimeSpan.FromSeconds(5)); }
            catch (AbandonedMutexException) { entered = true; }
            if (!entered) throw new IOException("Another operation is editing this configuration.");
            try { return Execute(words, command, file, bootstrap); }
            finally { guard.ReleaseMutex(); }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException or ArgumentException
            or InvalidDataException or InvalidOperationException or JsonException or NotSupportedException
            or KeyNotFoundException or FormatException or OverflowException)
        {
            Console.Error.WriteLine($"Configuration rejected. {failure.Message}");
            return 2;
        }
    }

    private static int Execute(string[] words, string command, string file, MountOptions bootstrap)
    {
        byte[] original = File.ReadAllBytes(file);
        JsonObject current = ReadObject(original);
        if (command == "show" && words.Length <= 1)
        {
            var settings = Settings(current);
            Console.WriteLine(Describe(current, settings, bootstrap).ToJsonString(Output));
            return 0;
        }

        JsonObject proposed = command switch
        {
            "plan" or "apply" when words.Length == 2 => ReadObject(File.ReadAllBytes(words[1])),
            "set" when words.Length == 3 => EditValue(current, words[1], JsonNode.Parse(words[2]), remove: false),
            "unset" when words.Length == 2 => EditValue(current, words[1], null, remove: true),
            "rollback" when words.Length == 1 => Previous(current),
            _ => throw new ArgumentException("Usage: config show|plan <file>|apply <file>|set <section.field> <JSON>|unset <section.field>|rollback.")
        };
        proposed.Remove(History);
        var next = Settings(proposed);
        var changes = Changes(current, proposed);
        Console.WriteLine(Timing);
        Console.WriteLine(changes.ToJsonString(Output));
        if (changes.Count == 0)
        {
            Console.WriteLine("The effective file needs no changes.");
            return 0;
        }

        Validate(next, bootstrap, file);
        if (command == "plan")
        {
            Console.WriteLine("The proposed configuration passed validation.");
            return 0;
        }

        var before = (JsonObject)current.DeepClone();
        before.Remove(History);
        var history = (JsonArray?)current[History]?.DeepClone() ?? new JsonArray();
        history.Add(new JsonObject { ["time"] = DateTimeOffset.UtcNow.ToString("O"), ["operation"] = command,
            ["previous"] = before, ["changes"] = changes, ["activation"] = "restart" });
        proposed[History] = history;
        WriteAtomically(file, original, Encoding.UTF8.GetBytes(proposed.ToJsonString(Output) + "\n"));
        Console.WriteLine("Configuration and rollback record saved. Restart Monolith to apply.");
        return 0;
    }

    private static JsonObject ReadObject(byte[] bytes)
    {
        using var json = JsonDocument.Parse(bytes.AsMemory().Span.StartsWith(new byte[] { 0xef, 0xbb, 0xbf })
            ? bytes.AsMemory(3) : bytes.AsMemory(), new JsonDocumentOptions { AllowDuplicateProperties = false });
        if (json.RootElement.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("Configuration must be a JSON object.");
        return JsonNode.Parse(json.RootElement.GetRawText())!.AsObject();
    }

    private static PreviewSettings Settings(JsonObject input) => PreviewSettings.Read(JsonDocument.Parse(input.ToJsonString()));

    private static JsonObject EditValue(JsonObject source, string name, JsonNode? value, bool remove)
    {
        var parts = name.Split('.');
        if (parts.Length != 2 || parts.Any(string.IsNullOrWhiteSpace) ||
            parts[0] is not ("Roots" or "Inference" or "Monolith" or "Embedding"))
            throw new ArgumentException("Use a setting name such as Inference.RamWeightCacheMiB.");
        var candidate = (JsonObject)source.DeepClone();
        if (candidate[parts[0]] is not JsonObject section)
        {
            if (remove) return candidate;
            section = new JsonObject();
            candidate[parts[0]] = section;
        }
        if (remove) section.Remove(parts[1]);
        else section[parts[1]] = value;
        return candidate;
    }

    private static JsonObject Previous(JsonObject current)
    {
        if (current[History] is JsonArray { Count: > 0 } history
            && history[history.Count - 1]?["previous"] is JsonObject previous)
            return (JsonObject)previous.DeepClone();
        throw new InvalidDataException("There is no previous configuration to restore.");
    }

    private static JsonArray Changes(JsonObject before, JsonObject after)
    {
        var changes = new JsonArray();
        foreach (string section in before.Select(x => x.Key).Union(after.Select(x => x.Key)).Order())
        {
            if (section == History) continue;
            var old = before[section] as JsonObject ?? new JsonObject();
            var next = after[section] as JsonObject ?? new JsonObject();
            foreach (string key in old.Select(x => x.Key).Union(next.Select(x => x.Key)).Order())
                if (!JsonNode.DeepEquals(old[key], next[key]) || old.ContainsKey(key) != next.ContainsKey(key))
                    changes.Add(new JsonObject { ["setting"] = $"{section}.{key}", ["before"] = old[key]?.DeepClone(),
                        ["after"] = next[key]?.DeepClone(), ["activation"] = "restart" });
        }
        return changes;
    }

    private static JsonObject Describe(JsonObject raw, PreviewSettings settings, MountOptions bootstrap)
    {
        var mounts = settings.BindRoots(bootstrap);
        var configuration = settings.BindModels(mounts);
        var model = configuration.Models.Single();
        var snapshot = SnapshotBudget.Read(model.RegistrationFile);
        var display = (JsonObject)JsonNode.Parse(JsonSerializer.Serialize(settings, Internal.InferenceJsonContext.Default.PreviewSettings))!;
        display.Remove(History);
        var rawInference = raw["Inference"] as JsonObject;
        foreach (string group in new[] { "Monolith", "Inference", "Embedding" })
        {
            var rows = display[group]!.AsObject();
            foreach (string key in rows.Select(entry => entry.Key).ToArray())
            {
                var configured = raw[group] is JsonObject section && section.TryGetPropertyValue(key, out var explicitValue)
                    && explicitValue is not null;
                rows[key] = Value(rows[key]?.DeepClone(), configured ? "explicit" : "default");
            }
        }
        var inference = display["Inference"]!.AsObject();
        void Budget(string name, long actual, long? automatic)
        {
            bool explicitProfile = snapshot is not null && name switch
            {
                "HostResidentMiB" => snapshot.Evidence.GetProperty("ramOrigin").GetString() == "explicit",
                "VramBudgetMiB" => snapshot.Evidence.GetProperty("vramOrigin").GetString() == "explicit",
                _ => false
            };
            string origin = rawInference?[name] is not null || explicitProfile
                ? "explicit" : automatic.HasValue ? "automatic" : "default";
            inference[name] = Value(JsonValue.Create(actual), origin, automatic, "bytes");
        }
        Budget("HostResidentMiB", configuration.Budget.RamBytes, snapshot?.Evidence.GetProperty("automaticRamBytes").GetInt64());
        Budget("RamWeightCacheMiB", model.WeightCacheBytes, snapshot?.WeightCacheBytes);
        Budget("RuntimeReserveMiB", model.RuntimeReserveBytes, snapshot?.RuntimeReserveBytes);
        Budget("VramBudgetMiB", model.VramBytes, snapshot?.Evidence.GetProperty("automaticVramBytes").GetInt64());
        Budget("SsdBudgetMiB", configuration.Budget.SsdBytes, snapshot is null ? null : configuration.Budget.SsdBytes);
        Budget("NpuBudgetMiB", configuration.Budget.NpuBytes, null);
        inference["ContextTokens"] = Value(JsonValue.Create(model.ContextTokens),
            rawInference?["ContextTokens"] is not null ? "explicit" : snapshot is null ? "default" : "automatic");
        display["Monolith"]!["InferenceAuditFile"] = Value(JsonValue.Create(settings.AuditPath(mounts)),
            settings.Monolith.InferenceAuditFile is null ? "default" : "explicit");
        display["Roots"] = new JsonObject
        {
            ["ConfigRoot"] = Value(JsonValue.Create(mounts.ConfigRoot), settings.Roots?.ConfigRoot is null ? "startup" : "explicit"),
            ["ModelRoot"] = Value(JsonValue.Create(mounts.ModelRoot), settings.Roots?.ModelRoot is null ? "startup" : "explicit"),
            ["VfsRoot"] = Value(JsonValue.Create(mounts.VfsRoot), settings.Roots?.VfsRoot is null ? "startup" : "explicit"),
            ["CapabilityRoot"] = Value(JsonValue.Create(mounts.CapabilityRoot), settings.Roots?.CapabilityRoot is null ? "startup" : "explicit")
        };
        if (snapshot is not null) display["AllocationEvidence"] = JsonNode.Parse(snapshot.Evidence.GetRawText());
        return display;
    }

    private static JsonObject Value(JsonNode? current, string origin, long? automatic = null, string? unit = null) =>
        new() { ["value"] = current, ["origin"] = origin, ["automatic"] = automatic, ["unit"] = unit,
            ["activation"] = "restart" };

    private static void Validate(PreviewSettings settings, MountOptions bootstrap, string file)
    {
        var mounts = settings.BindRoots(bootstrap);
        var configuration = settings.BindModels(mounts);
        long available = AvailableMemory();
        if (configuration.Budget.RamBytes > available)
            throw new InvalidDataException($"Host RAM budget requests {configuration.Budget.RamBytes} bytes; {available} bytes are available.");
        string audit = settings.AuditPath(mounts);
        if (string.Equals(audit, Path.GetFullPath(file), StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("The audit journal must not be appsettings.json.");
        ProbeAudit(audit);
        var embedding = settings.BindEmbedding(mounts);
        if (embedding.CpuThreads < 1 || embedding.MaxBatchSize < 1 || embedding.MaxTokens < 1 ||
            embedding.ModelDirectory is not { } embeddingDirectory ||
            !File.Exists(Path.Combine(embeddingDirectory, "model.onnx")) ||
            !File.Exists(Path.Combine(embeddingDirectory, "tokenizer.json")))
            throw new InvalidDataException("E5 requires its local model and tokenizer and positive execution limits.");
        using var catalog = DenseModelCatalog.Open(configuration);
    }

    private static long AvailableMemory()
    {
#if AIKERNEL_SNAPSHOT_SOURCE
        return DenseHostMemory.AvailableBytes();
#else
        return GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
#endif
    }

    private static void ProbeAudit(string path)
    {
        var file = new FileInfo(path);
        if (file.LinkTarget is not null || Directory.Exists(path))
            throw new InvalidDataException("The audit journal must be a regular file.");
        if (file.Exists)
        {
            using var existing = new FileStream(path, FileMode.Open, FileAccess.Write, FileShare.ReadWrite);
            existing.Flush(true);
        }
        string probe = Path.Combine(file.DirectoryName!, $".aikernel-audit-{Guid.NewGuid():N}");
        using var output = new FileStream(probe, FileMode.CreateNew, FileAccess.Write, FileShare.None, 4096,
            FileOptions.DeleteOnClose);
        output.WriteByte(0);
        output.Flush(true);
    }

    private static void WriteAtomically(string path, byte[] original, byte[] value)
    {
        string temporary = Path.Combine(Path.GetDirectoryName(path) ?? throw new InvalidDataException("Configuration directory is missing."), $".aikernel-settings-{Guid.NewGuid():N}");
        try
        {
            using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                stream.Write(value);
                stream.Flush(true);
            }
            if (!File.ReadAllBytes(path).AsSpan().SequenceEqual(original))
                throw new IOException("The configuration changed during validation. Retry with the current file.");
            File.Replace(temporary, path, null);
        }
        finally { if (File.Exists(temporary)) File.Delete(temporary); }
    }
}
