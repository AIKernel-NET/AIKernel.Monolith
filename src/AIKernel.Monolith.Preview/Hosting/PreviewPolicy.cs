using System.Security.Claims;
using AIKernel.Abstractions.Security;
using AIKernel.Dtos.Context;
using AIKernel.Dtos.Security;
using AIKernel.Enums;
using AIKernel.Hosting;

namespace AIKernel.Monolith.Preview;

internal sealed class PreviewPolicy(PreviewSettings settings) : IGuard, IPdp
{
    private const string Caller = "monolith-api";
    private const string Authentication = "monolith-bearer";

    internal static ClaimsPrincipal AuthenticatedCaller() =>
        new(new ClaimsIdentity([new Claim(ClaimTypes.Name, Caller)], Authentication));

    public Task<AccessDecision> EvaluateAsync(AccessRequest request)
    {
        var permitted = request.Principal.Identity is { IsAuthenticated: true, AuthenticationType: Authentication, Name: Caller } &&
            request.Environment?.GetValueOrDefault("rootRomId") == PreviewRom.Id.Value &&
            request.Environment.GetValueOrDefault("requestedModelId") == settings.Inference.ModelId &&
            Allows(request.Action, request.Resource);
        return Task.FromResult(new AccessDecision { Allowed = permitted, Reason = "Monolith authenticated local inference" });
    }

    public Task<bool> CanExecuteAsync(IPrincipal principal, string action, string resource) =>
        Task.FromResult(principal.GetId() == Caller && Allows(action, resource));

    public async Task<GuardAction> EnforceAsync(IPrincipal principal, string action, string resource) =>
        await CanExecuteAsync(principal, action, resource) ? GuardAction.Continue : GuardAction.Block;

    private bool Allows(string action, string resource) =>
        (action == "vfs.open" && resource == PreviewRom.ProviderId) ||
        (action == "model.execute" && resource == DenseModelHostingExtensions.GetProviderId(settings.Inference.ModelId));

    public Task<bool> CanAccessContextAsync(IPrincipal principal, UnifiedContextDto contract) => Task.FromResult(false);
    public Task<bool> CanReadAsync(IPrincipal principal, string resource) => Task.FromResult(false);
    public Task<bool> CanWriteAsync(IPrincipal principal, string resource) => Task.FromResult(false);
    public Task<GuardAction> OnFailureModeDetectedAsync(FailureMode mode, string context) => Task.FromResult(GuardAction.Block);
    public void AddPolicy(IPolicy policy) => throw new NotSupportedException("Preview uses a fixed local inference policy.");
    public bool RemovePolicy(string policyId) => false;
    public IReadOnlyList<IPolicy> GetPolicies() => [];
    public Task<PolicyEvaluationResult> EvaluatePoliciesAsync(UnifiedContextDto contract) => throw new NotSupportedException();
}
