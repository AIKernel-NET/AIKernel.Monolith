using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text;
using AIKernel.Abstractions.Context;
using AIKernel.Abstractions.Rom;
using AIKernel.Core.Context;
using AIKernel.Core.Rom;
using AIKernel.Core.Time;
using AIKernel.Dtos.Rom;
using AIKernel.Dtos.Vfs;
using AIKernel.Providers.Standard.FileSystem;
using AIKernel.Vfs;

namespace AIKernel.Monolith.Preview;

internal sealed class PreviewRom
{
    internal const string ProviderId = "providers.fs.memory";
    internal static readonly RomId Id = new("monolith-preview");
    private const string RomPath = "/monolith-preview.md";
    private string? fileHash;
    private readonly MemoryFileSystemProvider files;

    internal VfsCredentials Credentials { get; }

    public PreviewRom()
    {
        var token = Convert.ToHexString(RandomNumberGenerator.GetBytes(32));
        Credentials = new VfsCredentials { Token = token };
        files = new MemoryFileSystemProvider
        {
            CredentialValidator = supplied => string.Equals(supplied.Token, token, StringComparison.Ordinal)
        };
    }

    internal static void AddServices(IServiceCollection services)
    {
        services.AddSingleton<PreviewRom>();
        services.AddSingleton<IVfsProvider>(sp => sp.GetRequiredService<PreviewRom>().files);
        services.AddSingleton<IRomPathResolver>(new DictionaryRomPathResolver(new Dictionary<RomId, string> { [Id] = RomPath }));
        services.AddSingleton<IRomLoader>(sp => sp.GetRequiredService<PreviewRom>().CreateLoader(sp));
    }

    private RomLoader CreateLoader(IServiceProvider services)
    {
        var hash = fileHash ?? throw new InvalidOperationException("The operator ROM must be prepared before resolving Kernel.");
        return new RomLoader(services.GetRequiredService<IMarkdownFrontMatterParser>(),
            services.GetRequiredService<IRomSignatureVerifier>(), new Dictionary<string, string> { [RomPath] = hash },
            services.GetRequiredService<IKernelClock>());
    }

    internal async Task PrepareAsync(IServiceProvider services, string systemPrompt, CancellationToken cancellationToken)
    {
        var body = systemPrompt.ReplaceLineEndings("\n");
        var verifier = services.GetRequiredService<IRomSignatureVerifier>();
        var digest = await verifier.VerifyAsync(new RomSnapshotCandidate
        {
            RomId = Id,
            SourcePath = RomPath,
            Body = body,
            ExpectedHash = "",
            SecurityTags = ["internal"],
            Relations = [],
            AdditionalMetadata = ImmutableDictionary<string, string>.Empty
        }, cancellationToken);

        var markdown = $"---\nrom_id: {Id.Value}\nsecurity:\n  tags: [internal]\nsignature:\n  hash: '{digest.ActualHash}'\n---\n{body}";
        fileHash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(markdown)));
        await files.InitializeAsync();
        files.WriteText(RomPath, markdown);
    }
}
