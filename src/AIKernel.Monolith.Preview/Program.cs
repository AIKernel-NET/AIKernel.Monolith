using System.Text.Json;
using AIKernel.Abstractions.Events;
using AIKernel.Abstractions.Security;
using AIKernel.Hosting;
using AIKernel.Kernel;
using AIKernel.Monolith.Hosting;
using AIKernel.Monolith.Internal;
using AIKernel.Monolith.Preview;
using AIKernel.Providers.Embedding;
using ModelContextProtocol.AspNetCore;

var mounts = MountOptions.From(args, Environment.GetEnvironmentVariables());
var validation = mounts.Validate();
if (!validation.IsValid)
{
    foreach (var reason in validation.Errors) Console.Error.WriteLine(reason);
    return 2;
}

using var api = ApiRequestGate.FromEnvironment(Environment.GetEnvironmentVariable, out var error);
if (api is null)
{
    Console.Error.WriteLine(error);
    return 2;
}

try
{
    var settings = PreviewSettings.Read(mounts);
    using var placement = new PlacementListener();
    var builder = WebApplication.CreateSlimBuilder();
    builder.WebHost.UseUrls(settings.Monolith.ListenUrl);
    builder.WebHost.ConfigureKestrel(server => server.Limits.MaxRequestBodySize = 2 << 20);
    builder.Services.AddHttpContextAccessor();
    builder.Services.ConfigureHttpJsonOptions(json =>
        json.SerializerOptions.TypeInfoResolverChain.Insert(0, InferenceJsonContext.Default));
    builder.Services.AddSingleton(mounts);
    builder.Services.AddSingleton(settings);
    builder.Services.AddSingleton<IAuditEventWriter, FileInferenceAuditWriter>();
    builder.Services.AddSingleton<PreviewPolicy>();
    builder.Services.AddSingleton<IGuard>(sp => sp.GetRequiredService<PreviewPolicy>());
    builder.Services.AddSingleton<IPdp>(sp => sp.GetRequiredService<PreviewPolicy>());
    builder.Services.AddSingleton(_ => new LocalEmbeddingProvider(settings.BindEmbedding(mounts)));
    builder.Services.AddSingleton<PreviewInference>();
    PreviewRom.AddServices(builder.Services);
    builder.Services.AddAIKernelCore(builder.Configuration)
        .WithConfiguredDenseModels(_ => settings.BindModels(mounts));
    builder.Services.AddAIKernelKernel();
    builder.Services.AddPreviewMcp();

    await using var app = builder.Build();
    var stopping = app.Lifetime.ApplicationStopping;
    var embedding = app.Services.GetRequiredService<LocalEmbeddingProvider>();
    await embedding.InitializeAsync();
    if (!await embedding.IsAvailableAsync()) throw new InvalidDataException("The local E5 model is unavailable.");
    await app.Services.GetRequiredService<PreviewRom>().PrepareAsync(app.Services, settings.Inference.SystemPrompt, stopping);

    // Resolve the SDK's single verified session while the listener is installed and before Kestrel starts.
    var catalog = app.Services.GetRequiredService<DenseModelCatalog>();
    var session = catalog.GetSession(settings.Inference.ModelId);
    var selected = placement.GetRequiredSelection(session);
    var inference = app.Services.GetRequiredService<PreviewInference>();
    await inference.RecordPlacementAsync(selected, catalog, session, stopping);

    app.Use((context, next) =>
    {
        context.Response.Headers.CacheControl = "no-store";
        context.Response.Headers["X-Request-Id"] = context.TraceIdentifier;
        if (settings.Monolith.DebugChatEnabled && HttpMethods.IsGet(context.Request.Method) && context.Request.Path == "/debug/chat")
            return next(context);
        return api.InvokeAsync(context, authenticated =>
        {
            authenticated.User = PreviewPolicy.AuthenticatedCaller();
            return next(authenticated);
        });
    });
    app.MapPreviewApi(settings.Monolith.DebugChatEnabled);
    app.MapMcp("/mcp");

    await app.RunAsync();
    return 0;
}
catch (Exception failure) when (failure is ArgumentException or InvalidDataException or InvalidOperationException
    or IOException or UnauthorizedAccessException or JsonException or NotSupportedException)
{
    Console.Error.WriteLine($"Monolith startup failed. {failure.Message}");
    return 2;
}
